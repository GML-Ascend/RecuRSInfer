"""Full-prompt peak-block pre-admission guard for chunked-prefill zero-preemption control."""

from math import ceil

from ...level1.kv.layout import blocks as layout_blocks
from ...records import check


class FullPromptAdmissionGuard:
    """Account for ALL uncomputed prompt blocks + P90 decode boundary crossings before admission.

    Under vLLM chunked prefill, `watermark_blocks` only checks the first prefill chunk
    (e.g. 4,096 tokens = 4 blocks). When multiple 14k+ prompts are admitted on chunk 1,
    their remaining uncomputed chunks can exhaust the KV pool and trigger preemptions.

    Supports both single-group (`block_size`) and multi-group hybrid KV layouts (`sizes`,
    e.g. Qwen4 `(None, 1152, 12288, 12288, 12288, 12288)` or `(None, 1152, 1152, 1152, 1152, 1152)`),
    computing exact block boundary crossings across all KV groups via `level1.kv.layout.blocks`.
    """

    def __init__(
        self,
        block_size=1152,
        decode_reserve_per_req=2,
        min_free_reserve=4,
        p90_decode_tokens=None,
        sizes=None,
    ):
        check(type(block_size) is int and block_size > 0, "block_size")
        check(type(decode_reserve_per_req) is int and decode_reserve_per_req >= 0, "decode_reserve")
        check(type(min_free_reserve) is int and min_free_reserve >= 0, "min_free_reserve")
        if p90_decode_tokens is not None:
            check(type(p90_decode_tokens) is int and p90_decode_tokens >= 0, "p90_decode_tokens")
        if sizes is not None:
            sizes_t = tuple(sizes)
            check(len(sizes_t) > 0, "sizes")
            for item in sizes_t:
                check(item is None or (type(item) is int and item > 0), "sizes")
            self.sizes = sizes_t
        else:
            self.sizes = None
        self.block_size = block_size
        self.decode_reserve_per_req = decode_reserve_per_req
        self.min_free_reserve = min_free_reserve
        self.p90_decode_tokens = p90_decode_tokens
        self.admitted = 0
        self.deferred = 0

    def _blocks_for(self, tokens):
        if tokens <= 0:
            return 0
        if self.sizes is not None:
            return layout_blocks(self.sizes, tokens)
        return ceil(tokens / self.block_size)

    def uncomputed_blocks(self, prompt_tokens, computed_tokens=0):
        """Remaining prompt blocks not yet allocated for one request."""
        if prompt_tokens <= 0:
            return 0
        total_b = self._blocks_for(prompt_tokens)
        done_b = self._blocks_for(max(0, computed_tokens))
        return max(0, total_b - done_b)

    def forecast_extra_blocks(self, prompt_tokens, computed_tokens=0, p90_remaining=None):
        """Exact remaining blocks (uncomputed prompt + P90 decode boundary crossings)."""
        rem = self.p90_decode_tokens if p90_remaining is None else p90_remaining
        if rem is None:
            return self.uncomputed_blocks(prompt_tokens, computed_tokens) + self.decode_reserve_per_req
        total_horizon = max(prompt_tokens, computed_tokens) + max(0, int(rem))
        total_b = self._blocks_for(total_horizon) if total_horizon > 0 else 0
        done_b = self._blocks_for(max(0, computed_tokens)) if computed_tokens > 0 else 0
        return max(0, total_b - done_b)

    def select_admissions(self, free_blocks, running, waiting, p90_remaining=None):
        """Partition `waiting` into `(admit_indices, defer_indices)` without risking preemption.

        `running`: sequence of `(prompt_tokens, computed_tokens)` for active requests.
        `waiting`: sequence of `(prompt_tokens, computed_tokens)` for queued requests.
        """
        use_forecast = (self.p90_decode_tokens if p90_remaining is None else p90_remaining) is not None
        if use_forecast:
            committed = sum(self.forecast_extra_blocks(p, c, p90_remaining) for p, c in running)
        else:
            committed = sum(self.uncomputed_blocks(p, c) for p, c in running)
        active_count = len(running)
        admit = []
        defer = []
        remaining_free = max(0, int(free_blocks))

        for idx, (p, c) in enumerate(waiting):
            if use_forecast:
                need = max(1, self.forecast_extra_blocks(p, c, p90_remaining))
                reserve = self.min_free_reserve
            else:
                need = max(1, self.uncomputed_blocks(p, c))
                reserve = (active_count + 1) * self.decode_reserve_per_req + self.min_free_reserve

            # Always allow the first waiting request when nothing is running (deadlock-free).
            if active_count == 0 and not admit:
                admit.append(idx)
                committed += need
                active_count += 1
                self.admitted += 1
                continue
            if committed + need + reserve <= remaining_free:
                admit.append(idx)
                committed += need
                active_count += 1
                self.admitted += 1
            else:
                defer.append(idx)
                self.deferred += 1
        return admit, defer
