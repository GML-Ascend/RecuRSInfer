import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recursinfer.level1.distributed.plan import (
    ParallelPlan,
    candidates,
    choose,
    from_argv,
    from_env,
    plan,
    validate,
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