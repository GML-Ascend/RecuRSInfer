import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recursinfer.level1.distributed import audit, cli


class CLITests(TestCase):
    def test_plan_solve_json_and_markdown(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["plan-solve", "--dies", "2", "--model", "Qwen4-35B-A3B", "--no-les", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["recommended"], "dp2-ep2")

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = cli.main(["plan", "--dies", "8", "--model", "Qwen4-35B-A3B", "--json"])
        self.assertEqual(rc2, 0)
        data8 = json.loads(buf2.getvalue())
        self.assertEqual(data8["feasible_count"], 6)
        self.assertEqual(data8["recommended"], "dp8-tp1-les")

        buf3 = io.StringIO()
        with contextlib.redirect_stdout(buf3):
            rc3 = cli.main(["plan-solve", "--dies", "4", "--model", "GLM-5.3-Flash"])
        self.assertEqual(rc3, 0)
        self.assertIn("GLM-5.3-Flash", buf3.getvalue())

    def test_dp_sim_subcommand(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["dp-sim", "--dp", "4", "--tenants", "8", "--turns", "4", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["dp_size"], 4)
        self.assertEqual(len(data["summary"]), 4)

        # Single-policy invocation matches README §11.1 example verbatim.
        buf_one = io.StringIO()
        with contextlib.redirect_stdout(buf_one):
            rc_one = cli.main(["dp-sim", "--dp", "2", "--policy", "prefix_sticky", "--json"])
        self.assertEqual(rc_one, 0)
        one = json.loads(buf_one.getvalue())
        self.assertEqual(one["policy"], "prefix_sticky")
        self.assertEqual(one["dp_size"], 2)

        buf_sw = io.StringIO()
        with contextlib.redirect_stdout(buf_sw):
            rc_sw = cli.main(["dp-sim", "--dp", "2", "--aclgraph-cap", "16", "--slack-sweep", "--json"])
        self.assertEqual(rc_sw, 0)
        sw = json.loads(buf_sw.getvalue())
        self.assertEqual(sw["aclgraph_decode_cap"], 16)
        self.assertGreaterEqual(len(sw["rows"]), 4)

    def test_audit_golden_and_audit_dir(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["audit-golden", "--out", str(out)])
            self.assertEqual(rc, 0)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["passed_count"], 11)

            # Create a mini silicon run directory and verify audit-dir discovers & audits all artifacts.
            golden = audit.load_golden_dataset()
            run_dir = Path(tmp) / "silicon"
            (run_dir / "mig").mkdir(parents=True)
            (run_dir / "mig" / "report.json").write_text(json.dumps(golden["migrate"]), encoding="utf-8")
            (run_dir / "chunk").mkdir(parents=True)
            (run_dir / "chunk" / "report.json").write_text(json.dumps(golden["chunk_sweep"]), encoding="utf-8")
            (run_dir / "bench").mkdir(parents=True)
            (run_dir / "bench" / "report.json").write_text(json.dumps(golden["silicon_v2"]["bench_sweep"]), encoding="utf-8")
            (run_dir / "ep08").mkdir(parents=True)
            (run_dir / "ep08" / "report.json").write_text(json.dumps(golden["rsi_reports"]["ep08"]), encoding="utf-8")

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli.main(["audit-dir", "--dir", str(run_dir)])
            self.assertEqual(rc2, 0)
            drep = json.loads(buf2.getvalue())
            self.assertTrue(drep["passed"])
            self.assertGreaterEqual(drep["total_checks"], 11)

    def test_pd_solve_les_cal_and_prereg_subcommands(self):
        buf_pd = io.StringIO()
        with contextlib.redirect_stdout(buf_pd):
            rc_pd = cli.main(["pd-solve", "--dies", "8", "--decode-mode", "auto", "--json"])
        self.assertEqual(rc_pd, 0)
        pd_data = json.loads(buf_pd.getvalue())
        self.assertEqual(pd_data["total_dies"], 8)
        self.assertEqual(sum(pd_data["optimal_split"]), 8)

        buf_les = io.StringIO()
        with contextlib.redirect_stdout(buf_les):
            rc_les = cli.main(["les-cal", "--json"])
        self.assertEqual(rc_les, 0)
        les_data = json.loads(buf_les.getvalue())
        self.assertTrue(les_data["all_regimes_match"])
        self.assertTrue(les_data["sub1k_dp2_les_beats_tp2"])
        self.assertLess(les_data["speedup_mape"], 0.05)

        buf_pre = io.StringIO()
        with contextlib.redirect_stdout(buf_pre):
            rc_pre = cli.main(["prereg", "--dataset", "drain11", "--json"])
        self.assertEqual(rc_pre, 0)
        pre_data = json.loads(buf_pre.getvalue())
        self.assertEqual(pre_data["n"], 11)
        self.assertAlmostEqual(pre_data["rule_c_power"]["rule_c_rate"], 0.788129, places=5)
