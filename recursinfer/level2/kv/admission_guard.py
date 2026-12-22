"""Full-prompt peak-block pre-admission guard for chunked-prefill zero-preemption control."""

from math import ceil

from ...records import check


class FullPromptAdmissionGuard:
    """Account for ALL uncomputed prompt blocks of running + candidate requests before admission.

    Under vLLM chunked prefill, `watermark_blocks` only checks the first prefill chunk
    (e.g. 4,096 tokens = 4 blocks). When multiple 14k+ prompts are admitted on chunk 1,
    their remaining uncomputed chunks can exhaust the KV pool and trigger preemptions.
    This guard reserves full uncomputed prompt blocks + per-request decode headroom,
    guaranteeing deadlock-free progress when `running == 0` while deferring excess
    long cold prompts until enough blocks are free.
    """

    def __init__(self, block_size=1152, decode_reserve_per_req=2, min_free_reserve=4):
        check(type(block_size) is int and block_size > 0, "block_size")
        check(type(decode_reserve_per_req) is int and decode_reserve_per_req >= 0, "decode_reserve")
        check(type(min_free_reserve) is int and min_free_reserve >= 0, "min_free_reserve")
        self.block_size = block_size
        self.decode_reserve_per_req = decode_reserve_per_req
        self.min_free_reserve = min_free_reserve
        self.admitted = 0
        self.deferred = 0

    def uncomputed_blocks(self, prompt_tokens, computed_tokens=0):
        """Remaining prompt blocks not yet allocated for one request."""
        if prompt_tokens <= 0:
            return 0
        total_b = ceil(prompt_tokens / self.block_size)
        done_b = ceil(max(0, computed_tokens) / self.block_size)
        return max(0, total_b - done_b)

    def select_admissions(self, free_blocks, running, waiting):
        """Partition `waiting` into `(admit_indices, defer_indices)` without risking preemption.

        `running`: sequence of `(prompt_tokens, computed_tokens)` for active requests.
        `waiting`: sequence of `(prompt_tokens, computed_tokens)` for queued requests.
        """
        committed = sum(self.uncomputed_blocks(p, c) for p, c in running)
        active_count = len(running)
        admit = []
        defer = []
        remaining_free = max(0, int(free_blocks))

        for idx, (p, c) in enumerate(waiting):
            need = max(1, self.uncomputed_blocks(p, c))
            # Always allow the first waiting request when nothing is running (deadlock-free).
            if active_count == 0 and not admit:
                admit.append(idx)
                committed += need
                active_count += 1
                self.admitted += 1
                continue
            reserve = (active_count + 1) * self.decode_reserve_per_req + self.min_free_reserve
            if committed + need + reserve <= remaining_free:
                admit.append(idx)
                committed += need
                active_count += 1
                self.admitted += 1
            else:
                defer.append(idx)
                self.deferred += 1
        return admit, defer
