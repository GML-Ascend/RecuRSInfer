"""vLLM v1, synchronous scheduler. Switch only between drained replay waves."""

import json
import os
from pathlib import Path
from time import perf_counter_ns, time_ns

from vllm.v1.core.sched.scheduler import Scheduler

from .level2.kv.capacity import capacity
from .level2.scheduling.kv_bridge import kv_bridge_from_env
from .level2.scheduling.strategies import order_strategy_from_env, ppas_from_env, vel_from_env
from .level2.scheduling.strategies.common import env_bool, request_id
from .replay import Policy, scheduling_limits


class ReplayScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root = Path(os.environ["RSI_RUN"])
        self.limit = self.max_num_running_reqs, self.max_num_scheduled_tokens
        self.seq = None
        self._collect = os.environ.get("RSI_LEARN_TRACE") == "1"
        self._request_tags = {}
        self._model = None
        self._feedback = None
        self.rank = self._data_parallel_rank()
        self._order_strategy = order_strategy_from_env()
        self._ppas = ppas_from_env()
        self._velserve = vel_from_env()
        self._velserve_combo = env_bool("RSI_PPAS_VELSERVE_COMBO", False)
        self._strategy_seen_ns = {}
        self._kv_bridge = kv_bridge_from_env(self)
        self.emit(
            "ready",
            limit=self.limit,
            blocks=self.kv_cache_config.num_blocks,
            block_size=self.block_size,
            layout=capacity(self.kv_cache_manager, self.kv_cache_config.num_blocks, []),
            execution=os.environ.get("RSI_EXEC", "decode_graph"),
        )

    def _data_parallel_rank(self):
        """Rank of this scheduler in the data-parallel group (0 when dp == 1)."""
        parallel = getattr(getattr(self, "vllm_config", None), "parallel_config", None)
        if getattr(parallel, "data_parallel_size", 1) > 1:
            for name in ("data_parallel_rank", "data_parallel_index"):
                value = getattr(parallel, name, None)
                if type(value) is int and value >= 0:
                    return value
        return int(os.environ.get("VLLM_DP_RANK", "0") or 0)

    def emit(self, event, **values):
        with (self.root / "engine.jsonl").open("a", encoding="utf8") as f:
            print(
                json.dumps(dict(event=event, wave=self.seq, time_ns=time_ns(), rank=self.rank, **values)),
                file=f,
            )

    def _set_admission_limit(self, count):
        # vLLM 0.34 separates the admission counter from the runner slot count.
        if hasattr(self, "max_num_active_reqs"):
            self.max_num_active_reqs = count
        else:
            self.max_num_running_reqs = count

    def add_request(self, request):
        if not self.requests:
            path = self.root / "active.json"
            if path.exists():
                data = json.loads(path.read_text())
                p = data["policy"]
                Policy(**p)
                seqs, budget, reserve = p["seqs"], p["budget"], p["reserve"]
                if not (
                    1 <= seqs <= self.limit[0]
                    and seqs <= budget <= self.limit[1]
                    and 0 <= reserve < 1
                ):
                    raise ValueError("Policy outside the engine's launch envelope")
                continuing = self.seq == data["wave"]
                self.seq = data["wave"]
                self._rsi_policy = p
                if not continuing:
                    self._request_tags = {}
                    self._ingress_ns = []
                    self._strategy_seen_ns = {}
                if not continuing or p.get("planner") != "experience":
                    self._load_planner(p.get("planner"))
                self._rsi_age = {}
                self._set_admission_limit(seqs)
                self.max_num_scheduled_tokens = budget
                blocks = int(self.kv_cache_config.num_blocks * reserve)
                self.kv_cache_manager.watermark_blocks = blocks
                self.emit(
                    "applied",
                    policy=p,
                    watermark_blocks=blocks,
                    capacity=self.kv_cache_config.num_blocks,
                )
        if self._order_strategy is not None:
            self._strategy_seen_ns.setdefault(request_id(request), time_ns())
        if self._collect and self.seq is not None:
            tag = len(self._request_tags)
            self._request_tags[request.request_id] = tag
            ingress = round(request.arrival_time * 1e9)
            self._ingress_ns.append(ingress)
            self.emit(
                "arrival",
                tag=tag,
                prompt=request.num_prompt_tokens,
                limit=request.max_tokens,
                ingress_ns=ingress,
            )
        return super().add_request(request)

    def _apply_order_strategy(self):
        """Reorder the FCFS waiting queue when an optional order strategy is enabled."""
        if self._order_strategy is None or not len(self.waiting):
            return
        pending = list(self.waiting)
        now_s = time_ns() / 1e9
        seen_s = {rid: stamp / 1e9 for rid, stamp in self._strategy_seen_ns.items()}
        ordered = self._order_strategy.order(pending, now_s, seen_s)
        if [id(req) for req in ordered] == [id(req) for req in pending]:
            return
        pop_request = getattr(self.waiting, "pop_request", None)
        add_request = getattr(self.waiting, "add_request", None)
        if callable(pop_request) and callable(add_request):
            for _ in pending:
                pop_request()
            for req in ordered:
                add_request(req)
        else:
            self.waiting[:] = ordered

    def _adjust_budget(self, policy_budget):
        """Tighten the active policy token budget using optional strategies."""
        budget = int(policy_budget)
        pressure = False
        if self._ppas is not None:
            budget, pressure = self._ppas.select(budget, self.running, self.waiting)
        if self._velserve is not None:
            vel_budget = self._velserve.budget(policy_budget)
            if self._ppas is not None and self._velserve_combo and pressure:
                budget = vel_budget
            else:
                budget = min(budget, vel_budget)
        if self._kv_bridge is not None:
            return self._kv_bridge.clamp_budget(policy_budget, budget)
        return max(1, min(int(policy_budget), budget))

    def _load_planner(self, planner):
        self._feedback = None
        if not planner:
            return
        from .decode import load_policy

        self._model = load_policy(self.root, os.environ.get("RSI_EXEC", "decode_graph"))
        self.emit("model", digest=self._model["digest"])
        if not self._collect:
            raise RuntimeError("Request events required")
        if planner == "experience":
            from .experience import load_decision

            decision = json.loads((self.root / "decision.json").read_text())
            self._candidate, self._feedback = load_decision(decision, self._model, self._rsi_policy)
            self.emit("decision", digest=decision["digest"])
        else:
            from .feedback import Feedback

            self._feedback = Feedback(self._model, False)

    def _select(self, action, kv_hint=None):
        if not self.waiting:
            return None
        start = perf_counter_ns()
        pending = list(self.waiting)
        ages = self._rsi_age = {
            r.request_id: self._rsi_age.get(r.request_id, 0) + 1 for r in pending
        }
        pending.sort(key=lambda r: (-ages[r.request_id], r.arrival_time))

        def state(r):
            return [
                r.num_tokens,
                r.num_computed_tokens,
                max(1, r.max_tokens - r.num_output_tokens),
                r.num_prompt_tokens,
                r.num_output_tokens,
                self._request_tags.get(r.request_id, -1),
            ]

        live_reqs = list(self.running)
        pending_window = pending[:20]
        live = [state(r) for r in live_reqs]
        waiting = [state(r) for r in pending_window]
        snapshot = dict(
            pending=waiting,
            live=live,
            budget=action["budget"],
            slots=action["seqs"],
            protected=ages[pending[0].request_id] >= 24,
            **capacity(self.kv_cache_manager, self.kv_cache_config.num_blocks, live),
        )
        snapshot["ages"] = [ages[r.request_id] for r in pending_window]
        if self._kv_bridge is not None:
            snapshot = self._kv_bridge.enrich_snapshot(
                snapshot,
                live_reqs,
                pending_window,
                free_blocks=self.kv_cache_manager.block_pool.get_num_free_blocks(),
            )
            if kv_hint is not None:
                snapshot["kv_hint"] = kv_hint
        planner = self._rsi_policy["planner"]
        candidate = self._candidate if planner == "experience" else None
        choice = self._feedback.decide(
            snapshot, self._ingress_ns, self._decision_ns, candidate, action["watermark"]
        )
        if choice["plan"]:
            ordered = [pending[i] for i in choice["order"]] + pending[len(waiting) :]
            for _ in pending:
                self.waiting.pop_request()
            for req in ordered:
                self.waiting.add_request(req)
            action["seqs"] = min(action["seqs"], max(1, len(live) + choice["plan"]["admit"]))
            self.scheduler_reserve_full_isl = False
        if "full_guard" in snapshot:
            snapshot = {k: v for k, v in snapshot.items() if k != "full_guard"}
        return dict(**choice, snapshot=snapshot, elapsed_us=(perf_counter_ns() - start) // 1000)

    def _free_request_blocks(self, request):
        if request.is_finished():
            self._strategy_seen_ns.pop(request_id(request), None)
        if not self._collect or self.seq is None:
            return super()._free_request_blocks(request)
        before = self.kv_cache_manager.block_pool.get_num_free_blocks()
        done = request.is_finished()
        result = super()._free_request_blocks(request)
        after = self.kv_cache_manager.block_pool.get_num_free_blocks()
        if done and self._feedback is not None:
            self._feedback.release(
                request.num_prompt_tokens, request.num_output_tokens, request.max_tokens
            )
        self.emit(
            "release" if done else "evict",
            tag=self._request_tags[request.request_id],
            prompt=request.num_prompt_tokens,
            limit=request.max_tokens,
            generated=request.num_output_tokens,
            status=request.status.name,
            freed=after - before,
        )
        return result

    def schedule(self, *args, **kwargs):
        self._decision_ns = time_ns()
        lookahead = None
        effective_budget = None
        kv_hint = None
        kv_action = None
        reserve_full = getattr(self, "scheduler_reserve_full_isl", True)
        if self.seq is not None:
            before = dict(
                K=int(self.kv_cache_manager.usage * 100), R=len(self.running), Q=len(self.waiting)
            )
            action = scheduling_limits(
                self._rsi_policy, before["R"], self.kv_cache_config.num_blocks
            )
            kv_action = action
            if self._kv_bridge is not None:
                kv_action, kv_hint = self._kv_bridge.step_limits(
                    self._rsi_policy,
                    before["R"],
                    self.kv_cache_manager.block_pool.get_num_free_blocks(),
                    self.kv_cache_config.num_blocks,
                    expert_miss_rate=self._kv_bridge.read_expert_miss_rate(self),
                )
            if self._rsi_policy.get("planner"):
                lookahead = self._select(action, kv_hint=kv_hint)
            elif self._order_strategy is not None:
                self._apply_order_strategy()
            effective_seqs = min(action["seqs"], kv_action["seqs"])
            effective_watermark = max(action["watermark"], kv_action["watermark"])
            self._set_admission_limit(effective_seqs)
            effective_budget = self._adjust_budget(kv_action["budget"])
            self.max_num_scheduled_tokens = effective_budget
            self.kv_cache_manager.watermark_blocks = effective_watermark
        running_before = set(id(r) for r in self.running) if self._kv_bridge is not None else None
        started_ns = perf_counter_ns()
        try:
            result = super().schedule(*args, **kwargs)
        finally:
            self.scheduler_reserve_full_isl = reserve_full
        if self._kv_bridge is not None and running_before is not None:
            newly_admitted = [r for r in self.running if id(r) not in running_before]
            if newly_admitted:
                self._kv_bridge.record_admitted(newly_admitted)
        if (
            self._velserve is not None
            and self.seq is not None
            and any(getattr(r, "num_output_tokens", 0) > 0 for r in self.running)
        ):
            self._velserve.observe((perf_counter_ns() - started_ns) / 1e6)
        if self.seq is not None and (self.requests or result.total_num_scheduled_tokens):
            per_req = list(result.num_scheduled_tokens.values())
            if self._feedback is not None:
                self._feedback.dispatched(self._decision_ns, per_req)
            extra = {}
            preempt_n = len(getattr(result, "preempted_req_ids", None) or ())
            if self._kv_bridge is not None:
                used_b = (
                    self.kv_cache_config.num_blocks
                    - self.kv_cache_manager.block_pool.get_num_free_blocks()
                )
                self._kv_bridge.observe_step_outcome(
                    preemptions=preempt_n,
                    actual_used_blocks=used_b,
                    per_request_tokens=per_req,
                )
                extra["kv_hint"] = kv_hint
                extra["kv_action"] = kv_action
                extra["kv_bridge"] = self._kv_bridge.audit_snapshot()
            self.emit(
                "step",
                decision_ns=self._decision_ns,
                before=before,
                action=action,
                effective_budget=effective_budget,
                lookahead=lookahead,
                running=len(self.running),
                waiting=len(self.waiting),
                tokens=result.total_num_scheduled_tokens,
                per_request=per_req,
                preemptions=preempt_n,
                kv=self.kv_cache_manager.usage,
                **extra,
            )
        return result
