# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pipeline Parallelism utils for V2 Model Runner."""

import os as _os
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from vllm.distributed.parallel_state import get_pp_group
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.buffer_utils import async_copy_to_gpu
from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass
class PendingRecv:
    """Per-step slot data for a deferred postprocess on the main stream."""

    event: torch.cuda.Event

    sampled_tokens: torch.Tensor  # [num_reqs, max_sample_len]
    num_sampled: torch.Tensor  # [num_reqs]
    num_rejected: torch.Tensor  # [num_reqs]
    idx_mapping: torch.Tensor  # [num_reqs]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # Records which rows need a deferred postprocess (bool).
    need_sampled_mask: np.ndarray  # [num_reqs]
    # Snapshot of slot generation counters at receive time, used to
    # detect requests aborted since then.
    gen_at_receive_np: np.ndarray  # [num_reqs]


def compute_need_sampled_mask(input_batch: InputBatch) -> np.ndarray | None:
    """Return a bool array of shape `[input_batch.num_reqs]` marking requests
    with outputs that might be needed in a subsequent (decode) step.
    Returns None if no sampled outputs are needed in the requests' next step."""

    old_computed = input_batch.num_computed_tokens_np
    prefill_len = input_batch.prefill_len_np
    max_seq_len = input_batch.max_seq_len_np
    assert max_seq_len is not None  # always populated under PP
    # Exclude non-final prefill chunks (they don't produce a sample).
    produces_sample = old_computed + input_batch.num_scheduled_tokens >= prefill_len
    # Exclude requests that we know are finished.
    not_finishing = np.maximum(old_computed, prefill_len) + 1 < max_seq_len
    need_sampled_mask = produces_sample & not_finishing
    import os as _os

    if _os.getenv("INKLING_DEBUG_PP") == "1":
        from vllm.logger import init_logger as _il

        try:
            _r = torch.distributed.get_rank()
        except Exception:
            _r = -1
        _il(__name__).info(
            "PPDBG rank=%s produces_sample.any()=%s num_reqs=%s old_computed=%s "
            "num_sched=%s prefill_len=%s max_seq_len=%s produces_sample=%s",
            _r,
            bool(produces_sample.any()),
            input_batch.num_reqs,
            old_computed.tolist(),
            np.asarray(input_batch.num_scheduled_tokens).tolist(),
            prefill_len.tolist(),
            max_seq_len.tolist(),
            produces_sample.tolist(),
        )
    # Gate whether the broadcast collective runs on the rank-invariant
    # `produces_sample` (derived from prefill_len/num_scheduled_tokens, which
    # agree on every PP rank), NOT on `need_sampled_mask.any()`. Under spec
    # decode `not_finishing` reads the locally-skewed num_computed_tokens_np
    # (optimistic on non-last rank, accepted on last rank), so gating on it can
    # flip .any() between ranks and leave a broadcast send/recv unpaired ->
    # PP deadlock. `not_finishing` is retained inside need_sampled_mask for
    # per-row filtering at consume time (get_prev_sampled_outputs).
    return need_sampled_mask if produces_sample.any() else None


class PPHandler:
    """Runs the PP sampled-token broadcast/recv on a side stream so the
    default stream isn't gated by the matching peer call. Step T's recv is
    consumed at step T+pp_size via `get_prev_sampled_outputs`.

    Uses a dedicated NCCL communicator (sibling of the PP `device_group`)
    for the broadcast so it does not serialize on the wire with the
    inter-stage hidden-state p2p send/recv ops.
    """

    def __init__(
        self, max_num_reqs: int, num_speculative_steps: int, device: torch.device
    ):
        self.is_last_rank = get_pp_group().is_last_rank
        self.last_rank = get_pp_group().last_rank
        self.max_sample_len = num_speculative_steps + 1
        self.device = device
        self.main_stream = torch.cuda.current_stream(device)
        self.broadcast_stream = torch.cuda.Stream(device)

        # On non-last ranks, a FIFO with one entry per in-flight step: the entry
        # pushed by step T's `receive` is consumed pp_size steps later. Pre-seeded
        # with pp_size None placeholders so the first pp_size consumes are no-ops.
        # None means no postprocess is pending for that step (broadcast skipped).
        self.queue: deque[PendingRecv | None] = (
            deque() if self.is_last_rank else deque([None] * get_pp_group().world_size)
        )

        # Per req-index generation counter, incremented every time a request
        # index is freed in RequestStats. Used for invalidating freed req data
        # between PP decodes.
        self.req_idx_gen_np = np.zeros(max_num_reqs, dtype=np.int32)

        # Dedicated subgroup for the sampled-token broadcast.
        self.broadcast_group = get_pp_group().make_sibling_device_group(
            group_desc="pp_broadcast"
        )
        # The draft-token broadcast reuses the SAME communicator + side stream as
        # the sampled-token broadcast (proven cudagraph-safe): a fresh sibling
        # communicator used only during cudagraph replay faults on gfx908, and
        # sharing also avoids a second ~16MB NCCL communicator. FIFO ordering is
        # preserved because every spec step posts [sampled?, combined?, draft] in
        # the same order on both ranks (the sampled pair is gated by the same
        # deterministic mask on both ranks; draft is always posted).
        self.draft_broadcast_group = self.broadcast_group
        # Persistent staging buffers for the draft broadcast, allocated on first
        # use (dtype/width come from req_states.draft_tokens). Persistent because
        # a per-step allocation on the side stream, or handing RCCL a pointer into
        # the speculator's own buffer, both perturb block lifetimes underneath
        # cudagraph replay -> "page not present" on gfx908.
        self._max_num_reqs = max_num_reqs
        self._draft_send_buf: torch.Tensor | None = None
        self._draft_recv_buf: torch.Tensor | None = None
        # Scatters owed to the main stream: (event, store, idx_mapping, num_reqs).
        # Holding idx_mapping here also keeps it alive past the step that made it.
        self._draft_pending: list[
            tuple[torch.cuda.Event, torch.Tensor, torch.Tensor, int]
        ] = []

    def broadcast_draft(self, draft_tokens: torch.Tensor) -> None:
        """Last rank: publish the just-proposed draft ids to earlier ranks.

        Runs on the dedicated broadcast side-stream (like the sampled-token
        broadcast) so it does not issue a collective on the main/default stream
        during cudagraph replay, which faults on gfx908.
        """
        assert self.is_last_rank
        num_reqs, width = draft_tokens.shape
        if self._draft_send_buf is None:
            self._draft_send_buf = torch.empty(
                self._max_num_reqs,
                width,
                dtype=draft_tokens.dtype,
                device=self.device,
            )
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            # Copy out rather than broadcasting draft_tokens directly: it is a
            # view of the speculator's persistent buffer, which the next step's
            # propose() overwrites in place. record_stream cannot protect a
            # buffer that is never freed, so an in-flight broadcast could
            # otherwise ship a mix of this step's and the next step's ids.
            send = self._draft_send_buf[:num_reqs]
            send.copy_(draft_tokens)
            torch.distributed.broadcast(
                send, src=self.last_rank, group=self.draft_broadcast_group
            )

    def receive_draft(
        self,
        store: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_reqs: int,
        width: int,
        dtype: torch.dtype,
    ) -> None:
        """Non-last rank: receive the draft ids proposed on the last rank.

        Only the collective runs here, into a persistent side-stream buffer. The
        scatter into ``store`` (req_states.draft_tokens) is deferred to
        ``wait_draft`` so it runs on the MAIN stream — exactly the discipline
        ``receive`` uses for the sampled tokens. Scattering here instead would
        dereference ``idx_mapping``, a main-stream-owned per-step allocation,
        from the side stream; under cudagraph replay the main stream races ahead,
        recycles that block, and the scatter writes through garbage indices.
        """
        assert not self.is_last_rank
        # One receive per step, drained by wait_draft at the top of the next
        # step's prepare_inputs. A second receive before that drain would have
        # the earlier scatter read this step's data out of the shared buffer.
        assert not self._draft_pending, "draft receive not drained by wait_draft"
        if self._draft_recv_buf is None:
            self._draft_recv_buf = torch.empty(
                self._max_num_reqs, width, dtype=dtype, device=self.device
            )
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            buf = self._draft_recv_buf[:num_reqs]
            torch.distributed.broadcast(
                buf, src=self.last_rank, group=self.draft_broadcast_group
            )
            event = self.broadcast_stream.record_event()
        self._draft_pending.append((event, store, idx_mapping, num_reqs))

    def wait_draft(self) -> None:
        """Non-last rank: complete any owed draft scatters on the main stream,
        before the combine kernel reads req_states.draft_tokens in the next
        step's input prep. No-op until the first receive.

        Drains a list rather than a single slot so a second receive_draft before
        a wait_draft cannot silently drop a scatter.
        """
        if not self._draft_pending:
            return
        assert self._draft_recv_buf is not None
        pending, self._draft_pending = self._draft_pending, []
        for event, store, idx_mapping, num_reqs in pending:
            self.main_stream.wait_event(event)
            store[idx_mapping] = self._draft_recv_buf[:num_reqs].to(store.dtype)

    def on_req_idx_freed(self, req_idx: int) -> None:
        self.req_idx_gen_np[req_idx] += 1

    def get_prev_sampled_outputs(self) -> dict[str, torch.Tensor] | None:
        """Consume the entry from pp_size steps ago and wait for its recv event,
        then filter out entries whose request was freed since `receive`.
        """
        if not self.queue:
            return None
        slot = self.queue.popleft()
        # Reserve this step's slot; `receive` overwrites it if applicable.
        self.queue.append(None)
        if slot is None:
            return None

        # Skip requests which did not need sampled output and/or those already
        # finished. The post_update kernel skips the -1 entries.
        freed = self.req_idx_gen_np[slot.idx_mapping_np] != slot.gen_at_receive_np
        exclude_mask = freed | ~slot.need_sampled_mask
        idx_mapping = slot.idx_mapping
        if exclude_mask.any():
            if exclude_mask.all():
                # No states require update anymore.
                return None
            # Filter excluded request indices.
            idx_mapping_np = np.where(exclude_mask, -1, slot.idx_mapping_np)
            idx_mapping = async_copy_to_gpu(idx_mapping_np, device=self.device)

        self.main_stream.wait_event(slot.event)
        return dict(
            sampled_tokens=slot.sampled_tokens,
            num_sampled=slot.num_sampled,
            num_rejected=slot.num_rejected,
            idx_mapping=idx_mapping,
        )

    def receive(self, input_batch: InputBatch) -> bool:
        """Returns True iff sampled tokens need to be gathered from *all*
        requests in the batch."""
        assert not self.is_last_rank
        need_sampled_mask = compute_need_sampled_mask(input_batch)
        if need_sampled_mask is None:
            # Leave this step's reserved slot as None.
            return False

        # Snapshot the per-slot generation counter so a later free of any of
        # these RequestStates request indices is detectable at consume time.
        gen_at_receive_np = self.req_idx_gen_np[input_batch.idx_mapping_np]

        num_reqs = input_batch.num_reqs
        if _os.getenv("INKLING_DEBUG_PP") == "1":
            from vllm.logger import init_logger as _il

            _il(__name__).info(
                "PPDBG RECV rank=%s expects sampled_tokens=[%s, %s] combined=[2, %s]",
                torch.distributed.get_rank(),
                num_reqs,
                self.max_sample_len,
                num_reqs,
            )
        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            sampled_tokens = torch.empty(
                num_reqs, self.max_sample_len, dtype=torch.int64, device=self.device
            )
            combined = torch.empty(2, num_reqs, dtype=torch.int32, device=self.device)
            torch.distributed.broadcast(
                sampled_tokens, src=self.last_rank, group=self.broadcast_group
            )
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            event = self.broadcast_stream.record_event()
            num_sampled, num_rejected = combined.unbind(dim=0)
            # Must record_stream since these were allocated on broadcast stream but
            # later used on the main stream.
            sampled_tokens.record_stream(self.main_stream)
            combined.record_stream(self.main_stream)
        self.queue[-1] = PendingRecv(
            event,
            sampled_tokens,
            num_sampled,
            num_rejected,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            need_sampled_mask,
            gen_at_receive_np,
        )
        return bool(need_sampled_mask.all())

    def broadcast(
        self,
        sampled_token_ids: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        input_batch: InputBatch,
    ) -> None:
        assert self.is_last_rank
        if compute_need_sampled_mask(input_batch) is None:
            # No request needs sampled outputs for a subsequent decode step.
            return

        assert sampled_token_ids.dtype == torch.int64

        if _os.getenv("INKLING_DEBUG_PP") == "1":
            from vllm.logger import init_logger as _il

            _il(__name__).info(
                "PPDBG SEND rank=%s sampled_token_ids.shape=%s num_sampled.shape=%s "
                "num_rejected.shape=%s max_sample_len=%s",
                torch.distributed.get_rank(),
                tuple(sampled_token_ids.shape),
                tuple(num_sampled.shape),
                tuple(num_rejected.shape),
                self.max_sample_len,
            )

        # The recv side allocates a fixed [num_reqs, max_sample_len] buffer, so
        # the broadcast element counts must match on both ranks. When the target
        # sampled fewer than max_sample_len tokens for this step (e.g. a step
        # with no accepted/proposed draft tokens, so sampled_token_ids is
        # [num_reqs, 1]), right-pad with -1 -- a sentinel the consumer skips via
        # num_sampled -- up to max_sample_len columns. Without this the sender
        # broadcasts fewer elements than the receiver expects and the PP
        # sampled-token broadcast deadlocks (RCCL watchdog timeout).
        n_cols = sampled_token_ids.shape[1]
        if n_cols < self.max_sample_len:
            padded = sampled_token_ids.new_full(
                (sampled_token_ids.shape[0], self.max_sample_len), -1
            )
            padded[:, :n_cols] = sampled_token_ids
            sampled_token_ids = padded

        if current_platform.is_xpu():
            self.main_stream.synchronize()

        with torch.cuda.stream(self.broadcast_stream):
            self.broadcast_stream.wait_stream(self.main_stream)
            torch.distributed.broadcast(
                sampled_token_ids.contiguous(),
                src=self.last_rank,
                group=self.broadcast_group,
            )
            combined = torch.stack((num_sampled, num_rejected), dim=0)
            torch.distributed.broadcast(
                combined, src=self.last_rank, group=self.broadcast_group
            )
            for tensor in (sampled_token_ids, num_sampled, num_rejected):
                tensor.record_stream(self.broadcast_stream)
