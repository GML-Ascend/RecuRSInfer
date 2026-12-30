from unittest import TestCase

from recursinfer.level1.distributed.hardware import ASCEND_910C_A3, GLM_5_3_FLASH, QWEN4_35B_A3B
from recursinfer.level1.distributed.planner import (
    PlannerConstraints,
    check_plan_feasibility,
    format_recommendation_markdown,
    recommend_plan,
    sensitivity_matrix,
)
from recursinfer.level1.distributed.topology import ascend_a3_topology


class PlannerTests(TestCase):
    def test_two_die_qwen4_recommends_dp2_ep2_without_les(self):
        topo = ascend_a3_topology(num_dies=2, devices="0,1")
        rec = recommend_plan(
            topo,
            model=QWEN4_35B_A3B,
            hardware=ASCEND_910C_A3,
            constraints=PlannerConstraints(include_les=False),
            objective="throughput",
        )
        self.assertEqual(rec["recommended"], "dp2-ep2")
        self.assertEqual(rec["feasible_count"], 3)
        md = format_recommendation_markdown(rec)
        self.assertIn("dp2-ep2", md)
        self.assertIn("Qwen4-35B-A3B", md)

    def test_eplb_rejects_dp_greater_than_one_plans(self):
        topo = ascend_a3_topology(num_dies=2, devices="0,1")
        proof_dp = check_plan_feasibility(
            "dp2-ep2", topo, constraints=PlannerConstraints(enable_eplb=True)
        )
        self.assertFalse(proof_dp.feasible)
        self.assertIn("eplb_dp_compatible", proof_dp.violations)

        rec = recommend_plan(
            topo, constraints=PlannerConstraints(enable_eplb=True, include_les=False)
        )
        self.assertEqual(rec["recommended"], "tp2")
        rejected_specs = {r["spec"] for r in rec["rejected"]}
        self.assertIn("dp2-ep2", rejected_specs)

    def test_ple_dp_shared_memory_rejects_dp_plans_on_16g_shm(self):
        topo = ascend_a3_topology(num_dies=2, devices="0,1", shm_gb=16.0)
        proof = check_plan_feasibility(
            "dp2-ep2", topo, constraints=PlannerConstraints(dp_shared_memory=True)
        )
        self.assertFalse(proof.feasible)
        self.assertIn("ple_shm_safe", proof.violations)

    def test_glm_rejects_les_plans_and_scales_to_eight_dies(self):
        topo8 = ascend_a3_topology(num_dies=8)
        rec = recommend_plan(
            topo8,
            model=GLM_5_3_FLASH,
            hardware=ASCEND_910C_A3,
            constraints=PlannerConstraints(include_les=True, min_kv_blocks=16),
            objective="balanced",
        )
        self.assertIsNotNone(rec["recommended"])
        rejected = {r["spec"]: r["violations"] for r in rec["rejected"]}
        self.assertIn("dp8-tp1-les", rejected)
        self.assertIn("les_supported", rejected["dp8-tp1-les"])

    def test_aclgraph_guard_flags_sub_4096_budget(self):
        topo = ascend_a3_topology(num_dies=2, devices="0,1")
        proof = check_plan_feasibility(
            "dp2-ep2",
            topo,
            constraints=PlannerConstraints(max_num_batched_tokens=2048, require_aclgraph_safe=True),
        )
        self.assertFalse(proof.feasible)
        self.assertIn("aclgraph_budget_safe", proof.violations)

    def test_sensitivity_matrix_covers_grid(self):
        rows = sensitivity_matrix(batch_sizes=(4, 16, 32), chunk_budgets=(4096, 8192))
        self.assertEqual(len(rows), 6)
        by_key = {(r["batch_seqs"], r["chunk_budget"]): r for r in rows}
        # Low concurrency favors TP=2 weight bandwidth split; high concurrency favors DP=2+EP=2.
        self.assertEqual(by_key[(4, 4096)]["recommended"], "tp2")
        self.assertEqual(by_key[(16, 8192)]["recommended"], "dp2-ep2")
        self.assertEqual(by_key[(32, 8192)]["recommended"], "dp2-ep2")
        self.assertGreaterEqual(
            by_key[(16, 8192)]["predicted_tok_s"], by_key[(16, 4096)]["predicted_tok_s"]
        )

    def test_single_die_and_eight_die_qwen4_with_les_breakable_aclgraph(self):
        # 1-die Qwen4 supports tp1-les with Breakable FULL_DECODE_ONLY ACLGraph.
        topo1 = ascend_a3_topology(num_dies=1, devices="0")
        rec1 = recommend_plan(topo1, model=QWEN4_35B_A3B, hardware=ASCEND_910C_A3)
        self.assertEqual(rec1["recommended"], "tp1-les")
        self.assertEqual(rec1["ranked"][0]["les_aclgraph_regime"], "full_decode_aclgraph")

        # 8-die (4-card) Qwen4 has all 6 plans feasible once multi-card host RAM is modeled.
        topo8 = ascend_a3_topology(num_dies=8)
        rec8 = recommend_plan(topo8, model=QWEN4_35B_A3B, hardware=ASCEND_910C_A3)
        self.assertEqual(rec8["feasible_count"], 6)
        self.assertEqual(rec8["recommended"], "dp8-tp1-les")

        # Violating sparse_pipeline=False rejects LES Breakable ACLGraph constraint.
        topo2 = ascend_a3_topology(num_dies=2, devices="0,1")
        bad_sparse = check_plan_feasibility(
            "dp2-tp1-les", topo2,
            constraints=PlannerConstraints(les_aclgraph=True, les_sparse_pipeline=True),
        )
        self.assertFalse(bad_sparse.feasible)
        self.assertIn("les_aclgraph_constraints", bad_sparse.violations)

        # Strict in-bounds capture check rejects c=48/die (96 total on dp=2 > 16*2=32).
        over = check_plan_feasibility(
            "dp2-tp1-les", topo2,
            constraints=PlannerConstraints(
                max_num_seqs=96, les_aclgraph=True, require_les_aclgraph_in_bounds=True
            ),
        )
        self.assertFalse(over.feasible)
        self.assertIn("les_aclgraph_constraints", over.violations)
        self.assertEqual(over.cost.les_aclgraph_regime, "capture_overflow")

        # Sensitivity sweep shows 3-regime crossover: in-graph LES (bs=16) -> DP-EP (bs=48) -> KV-sharded TP (bs=96).
        mat = sensitivity_matrix(batch_sizes=(16, 48, 96), chunk_budgets=(8192,), include_les=True)
        by_bs = {r["batch_seqs"]: r for r in mat}
        self.assertEqual(by_bs[16]["recommended"], "dp2-tp1-les")
        self.assertEqual(by_bs[48]["recommended"], "dp2-ep2")
        self.assertEqual(by_bs[96]["recommended"], "tp2")
        self.assertEqual(by_bs[96]["feasible_count"], 4)
