"""End-to-end L3-01 KV-RSI multi-round optimization loop (L1-KV + L2-KV integration).

Wires workload prefix calibration, MTP/sub-block prerequisite filtering, RBF-UCB
policy recommendation, paired RecuRSInfer S-score evaluation, and persistent
incumbent adoption into a single runnable loop (supports both offline replay tests
and live Qwen4-35B-A3B hardware evaluators).
"""

from dataclasses import asdict
import json

from ...level1.kv.prefix import prefix_match_args, validate_shared_checkpoint_prereqs
from ...level2.kv.calibration import calibrate_prefix_policy
from ...level2.kv.experience_bank import KVExperienceBank
from ...level2.kv.policy_space import candidate_kv_policies
from ...level2.kv.telemetry import kv_context_features
from ...records import check


def policy_to_launch_config(policy, block_size=1152, match_unit=128, has_speculative=True, cache_root_base=None):
    """Translate a KVPolicy into vLLM CLI flags and L2-KV environment variables.

    Fails fast via L1-KV `validate_shared_checkpoint_prereqs` if sub-block shared
    checkpoints are requested without MTP/speculative decoding enabled.
    """
    if not policy.enable_prefix_mode:
        return {
            "cli_args": ["--no-enable-prefix-caching", "--enable-prompt-tokens-details"],
            "env": {
                "Q4_FINE_J": "0",
                "Q4_SELECTIVE_SPLIT": "0",
                "Q4_ADAPTIVE_GATE": "0",
                "Q4_CLOSED_LOOP": "0",
                "Q4_DYNAMIC_WATERMARK": "0",
                "Q4_FULL_PROMPT_GUARD": "0",
                **(
                    {"VLLM_CACHE_ROOT": f"{cache_root_base}/prefix_off"}
                    if cache_root_base
                    else {}
                ),
            },
            "cache_key": "prefix_off",
        }

    if policy.enable_subblock_checkpoint:
        validate_shared_checkpoint_prereqs(
            enable_prefix_caching=True,
            match_unit=match_unit,
            block_size=block_size,
            has_speculative=has_speculative,
        )
        cli_args = prefix_match_args(match_unit=match_unit, shared_checkpoint=True, prompt_details=True)
    else:
        cli_args = ["--enable-prefix-caching", "--enable-prompt-tokens-details"]

    env = {
        "Q4_FINE_J": "1" if policy.enable_subblock_checkpoint else "0",
        "Q4_SELECTIVE_SPLIT": "1" if policy.enable_subblock_checkpoint else "0",
        "Q4_ADAPTIVE_GATE": "1" if policy.enable_subblock_checkpoint else "0",
        "Q4_CLOSED_LOOP": "1" if policy.watermark_mode != "off" else "0",
        "Q4_DYNAMIC_WATERMARK": "1" if policy.watermark_mode == "dynamic" else "0",
        "Q4_FULL_PROMPT_GUARD": "1" if policy.watermark_mode == "full_guard" else "0",
        "Q4_GATE_INSTANT_MIN": str(policy.instant_min),
        "Q4_GATE_LOW_MIN": str(policy.low_min),
        "Q4_GATE_LOW_HITS": str(policy.low_hits),
        "RSI_DP_ROUTE_SLACK": str(policy.dp_route_slack),
    }
    if policy.chunk_budget != 4096:
        cli_args = list(cli_args) + ["--max-num-batched-tokens", str(policy.chunk_budget)]
    if policy.sched_rank == "lpm":
        env["RSI_KV_BRIDGE"] = "1"
        env["RSI_KV_FULL_GUARD"] = "1"
        env["RSI_SCHED_RANK"] = "lpm"
    if policy.expert_cache_slots > 0:
        env["RSI_EXPERT_CACHE_SLOTS"] = str(policy.expert_cache_slots)
        if policy.use_aclgraph_les:
            les_cfg = {
                "expert_offload_config": {
                    "enabled": True,
                    "tiered": True,
                    "num_device_experts": policy.expert_cache_slots,
                }
            }
        else:
            les_cfg = {
                "expert_offload_config": {
                    "enabled": True,
                    "tiered": True,
                    "num_device_experts": policy.expert_cache_slots,
                    "sparse_pipeline": True,
                    "lookahead": 2,
                    "prefetch_min_requests": 8,
                }
            }
        cli_args = list(cli_args) + ["--additional-config", json.dumps(les_cfg, separators=(",", ":"))]
        if policy.use_aclgraph_les:
            # vllm-ascend#4 `_supports_graph_descriptor` requires num_tokens * top_k <= num_slots
            max_bs = max(1, policy.expert_cache_slots // 8)
            cap_sizes = [s for s in (1, 2, 4, 8, 12, 16, 24, 32) if s <= max_bs]
            comp_cfg = {
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "use_breakable_cudagraph": True,
                "cudagraph_capture_sizes": cap_sizes,
            }
            cli_args = list(cli_args) + ["--compilation-config", json.dumps(comp_cfg, separators=(",", ":"))]
        else:
            cli_args = list(cli_args) + ["--enforce-eager"]
    cache_key = "subblock_on" if policy.enable_subblock_checkpoint else "native_apc"
    if policy.expert_cache_slots > 0:
        cache_key = f"{cache_key}_les{policy.expert_cache_slots}_{'ag' if policy.use_aclgraph_les else 'eager'}"
    if cache_root_base:
        env["VLLM_CACHE_ROOT"] = f"{cache_root_base}/{cache_key}"
    return {"cli_args": cli_args, "env": env, "cache_key": cache_key}


def les_graph_capture_sizes(expert_cache_slots, top_k=8):
    """Return ACLGraph decode capture sizes satisfying `num_tokens * top_k <= expert_cache_slots`."""
    check(type(expert_cache_slots) is int and expert_cache_slots > 0, "expert_cache_slots")
    check(type(top_k) is int and top_k > 0, "top_k")
    max_bs = expert_cache_slots // top_k
    return [s for s in (1, 2, 4, 8, 12, 16, 24, 32) if s <= max_bs]


class KVRSILoop:
    """Multi-round KV policy RSI runner backed by L2-KV calibrator & KVExperienceBank."""

    def __init__(
        self,
        bank=None,
        bank_path=None,
        block_size=1152,
        match_unit=128,
        dp_size=1,
        has_speculative=True,
        max_accuracy_drop=0,
        cache_root_base=None,
        tp_size=2,
        les_enabled=False,
    ):
        check(type(block_size) is int and block_size > 0, "block_size")
        check(type(match_unit) is int and match_unit > 0 and block_size % match_unit == 0, "match_unit")
        check(type(dp_size) is int and dp_size >= 1, "dp_size")
        check(type(tp_size) is int and tp_size >= 1, "tp_size")
        self.bank = bank if bank is not None else KVExperienceBank()
        self.bank_path = bank_path
        self.block_size = block_size
        self.match_unit = match_unit
        self.dp_size = dp_size
        self.tp_size = tp_size
        self.les_enabled = bool(les_enabled)
        self.has_speculative = bool(has_speculative)
        self.max_accuracy_drop = int(max_accuracy_drop)
        self.cache_root_base = cache_root_base

    def prepare_candidates(self, token_sequences, baseline_utilization=0.35):
        """Calibrate workload, filter by hardware prereqs, and build the 6-dim RSI context."""
        cal = calibrate_prefix_policy(
            token_sequences,
            block_size=self.block_size,
            match_unit=self.match_unit,
            dp_size=self.dp_size,
        )
        raw_candidates = candidate_kv_policies(cal, dp_size=self.dp_size, les_enabled=self.les_enabled)
        if self.has_speculative:
            candidates = raw_candidates
        else:
            candidates = [p for p in raw_candidates if not p.enable_subblock_checkpoint]
            if not candidates:
                # Fallback to native APC or prefix-off when MTP is absent.
                candidates = [raw_candidates[0].__class__(
                    enable_prefix_mode=cal["enable_prefix_mode"],
                    enable_subblock_checkpoint=False,
                    instant_min=cal["instant_min"],
                    low_min=cal["low_min"],
                    low_hits=cal["low_hits"],
                    dp_route_slack=cal["dp_route_slack"],
                    watermark_mode="dynamic" if cal["enable_prefix_mode"] else "off",
                )]

        stats = cal["stats"]
        ctx = kv_context_features(
            utilization=baseline_utilization,
            prompt_tokens=stats["total_tokens"],
            cached_tokens=stats["estimated_cached_tokens"],
            pressure="normal",
        )
        return cal, candidates, ctx

    def run_rounds(self, token_sequences, baseline_metrics, evaluate_fn, rounds=3, baseline_utilization=0.35):
        """Execute up to `rounds` UCB-guided paired trials and update incumbent."""
        check(type(rounds) is int and rounds >= 1, "rounds")
        cal, candidates, ctx = self.prepare_candidates(
            token_sequences,
            baseline_utilization=baseline_utilization,
        )
        tried = set()
        history = []
        adopted_count = 0

        for step in range(rounds):
            pool = [p for p in candidates if p not in tried] or list(candidates)
            best, ranked = self.bank.recommend(ctx, pool)
            policy = best["policy"]
            tried.add(policy)

            launch_cfg = policy_to_launch_config(
                policy,
                block_size=self.block_size,
                match_unit=self.match_unit,
                has_speculative=self.has_speculative,
                cache_root_base=self.cache_root_base,
            )
            cand_metrics = evaluate_fn(policy, launch_cfg)
            rec = self.bank.add_trial(
                ctx,
                policy,
                cand_metrics,
                baseline_metrics,
                max_accuracy_drop=self.max_accuracy_drop,
            )
            adopted = self.bank.adopt_if_better(rec)
            if adopted:
                adopted_count += 1
            history.append(
                {
                    "round": step + 1,
                    "policy": asdict(policy),
                    "ucb": best["ucb"],
                    "score": rec["score"],
                    "passed": rec["passed"],
                    "adopted": adopted,
                    "ranked_count": len(ranked),
                }
            )
            if self.bank_path is not None:
                self.bank.save(self.bank_path)

        return {
            "calibration": cal,
            "context": ctx,
            "rounds_run": len(history),
            "adopted_count": adopted_count,
            "incumbent": self.bank.incumbent,
            "history": history,
        }
