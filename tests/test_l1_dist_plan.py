import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recursinfer.level1.distributed.plan import (
    ExtendedParallelPlan,
    ParallelPlan,
    candidates,
    choose,
    extended_candidates,
    from_argv,
    from_env,
    make_extended_plan,
    plan,
    validate,
    validate_extended,
    write,
)


class PlanTests(TestCase):
    def test_candidates_for_pair(self):
        self.assertEqual(candidates(2), ["tp2", "tp2-ep", "dp2-ep2"])
        self.assertEqual(candidates(1), [])
        self.assertEqual(candidates(4), [])

    def test_tp2_is_default_and_historical(self):
        p = plan("tp2", "0,1")
        self.assertEqual((p.tp, p.dp, p.ep), (2, 1, 0))
        self.assertEqual(p.devices, (("0", "1"),))
        self.assertEqual(p.env(), {"TP": "2", "DP": "1", "EP": "0"})
        self.assertEqual(p.args(), ["--tensor-parallel-size", "2"])
        self.assertEqual(from_env({}), p)
        self.assertEqual(from_env({"TP": "2", "DP": "1", "EP": "0"}), p)

    def test_dp2_ep2_layout_and_args(self):
        p = plan("dp2-ep2", "3,7")
        self.assertEqual(p.devices, (("3",), ("7",)))
        self.assertEqual(
            p.args(),
            ["--tensor-parallel-size", "1", "--data-parallel-size", "2", "--enable-expert-parallel"],
        )
        self.assertEqual([d["name"] for d in p.domains()], ["dp", "ep"])
        self.assertEqual(p.domains()[1]["size"], 2)

    def test_tp2_ep_domains(self):
        p = plan("tp2-ep", "0,1")
        self.assertEqual([d["name"] for d in p.domains()], ["tp", "ep"])
        self.assertEqual(p.domains()[0]["ranks"], [0, 1])

    def test_rejects_bad_devices(self):
        for devices in ("0", "0,0", "0,1,2", "0,a", ""):
            with self.assertRaises(ValueError):
                plan("tp2", devices)

    def test_rejects_unknown_spec(self):
        with self.assertRaises(ValueError):
            plan("tp4", "0,1")

    def test_from_env_spec_overrides_degrees(self):
        self.assertEqual(from_env({"RSI_PLAN": "tp2-ep"}).spec, "tp2-ep")
        self.assertEqual(from_env({"TP": "1", "DP": "2", "EP": "2"}).spec, "dp2-ep2")
        with self.assertRaises(ValueError):
            from_env({"TP": "8"})
        with self.assertRaises(ValueError):
            from_env({"RSI_PLAN": "tp4"})

    def test_auto_selects_measured_best_plan(self):
        self.assertEqual(choose(2), "dp2-ep2")
        self.assertEqual(from_env({"RSI_PLAN": "auto", "ASCEND_RT_VISIBLE_DEVICES": "0,1"}).spec, "dp2-ep2")
        self.assertEqual(plan("auto", "2,3").devices, (("2",), ("3",)))
        self.assertEqual(plan("auto", "2,3").ep, 2)
        with self.assertRaises(ValueError):
            from_env({"RSI_PLAN": "auto", "ASCEND_RT_VISIBLE_DEVICES": "0"})

    def test_from_argv(self):
        self.assertEqual(from_argv(["--tensor-parallel-size", "2", "--max-num-seqs", "16"]), "tp2")
        self.assertEqual(
            from_argv(
                ["--tensor-parallel-size", "1", "--data-parallel-size", "2", "--enable-expert-parallel"]
            ),
            "dp2-ep2",
        )
        with self.assertRaises(ValueError):
            from_argv(["--tensor-parallel-size", "4"])

    def test_validate_and_write(self):
        p = plan("tp2")
        self.assertIs(validate(p), p)
        with self.assertRaises(ValueError):
            validate(ParallelPlan("tp2", 2, 1, 0, (("0",),)))
        with TemporaryDirectory() as tmp:
            path = write(Path(tmp) / "plan.json", p)
            data = json.loads(path.read_text())
            self.assertEqual(data["spec"], "tp2")
            self.assertEqual(data["devices"], [["0", "1"]])
            self.assertEqual(data["domains"][0]["name"], "tp")

    def test_extended_multi_die_and_les_catalog(self):
        self.assertEqual(extended_candidates(2), ["tp2", "tp2-ep", "dp2-ep2", "dp2-tp1-les"])
        self.assertEqual(extended_candidates(2, include_les=False), ["tp2", "tp2-ep", "dp2-ep2"])
        self.assertIn("tp2-dp2-ep4", extended_candidates(4))
        self.assertIn("tp2-dp4-ep8", extended_candidates(8))

        les = make_extended_plan("dp2-tp1-les", "0,1")
        self.assertEqual((les.tp, les.dp, les.ep, les.les_slots), (1, 2, 0, 128))
        self.assertEqual(les.env()["RSI_LES_SLOTS"], "128")
        self.assertIn("--expert-cache-slots", les.args())
        self.assertEqual([d["name"] for d in les.domains()], ["dp"])

        hybrid = make_extended_plan("tp2-dp2-ep4", "0,1,2,3")
        self.assertEqual(hybrid.devices, (("0", "1"), ("2", "3")))
        domain_names = [d["name"] for d in hybrid.domains()]
        self.assertEqual(domain_names, ["tp-0", "tp-1", "dp", "ep"])
        self.assertEqual(hybrid.domains()[0]["ranks"], [0, 1])
        self.assertEqual(hybrid.domains()[1]["ranks"], [2, 3])

        auto4 = make_extended_plan("auto", "0,1,2,3")
        self.assertEqual(auto4.spec, "dp4-ep4")
        self.assertEqual(extended_candidates(1), ["tp1-les"])
        self.assertEqual(extended_candidates(1, include_les=False), [])
        tp1_les = make_extended_plan("tp1-les", "0")
        cfg = tp1_les.les_aclgraph_config(top_k=8)
        self.assertTrue(cfg["enabled"])
        self.assertFalse(cfg["enforce_eager"])
        self.assertEqual(cfg["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertEqual(cfg["cudagraph_capture_sizes"], [1, 2, 4, 8, 12, 16])
        self.assertEqual(cfg["max_capture_bs"], 16)
        self.assertAlmostEqual(cfg["graph_memory_gb"], 0.22, places=3)
        # Violating sparse_pipeline=False / lookahead=0 / mode=0 disables Breakable ACLGraph.
        bad_cfg = tp1_les.les_aclgraph_config(top_k=8, sparse_pipeline=True)
        self.assertFalse(bad_cfg["enabled"])
        self.assertTrue(bad_cfg["enforce_eager"])
        with self.assertRaises(ValueError):
            validate_extended(ExtendedParallelPlan("dp2-tp1-les", 1, 2, 2, 128, (("0",), ("1",))))