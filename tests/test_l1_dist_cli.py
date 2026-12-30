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
            rc2 = cli.main(["plan-solve", "--dies", "4", "--model", "GLM-5.3-Flash"])
        self.assertEqual(rc2, 0)
        self.assertIn("GLM-5.3-Flash", buf2.getvalue())

    def test_dp_sim_subcommand(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["dp-sim", "--dp", "4", "--tenants", "8", "--turns", "4", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["dp_size"], 4)
        self.assertEqual(len(data["summary"]), 4)

    def test_audit_golden_and_audit_dir(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "audit.json"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cli.main(["audit-golden", "--out", str(out)])
            self.assertEqual(rc, 0)
            rep = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["passed_count"], 10)

            # Create a mini silicon run directory and verify audit-dir discovers & audits all artifacts.
            golden = audit.load_golden_dataset()
            run_dir = Path(tmp) / "silicon"
            (run_dir / "mig").mkdir(parents=True)
            (run_dir / "mig" / "report.json").write_text(json.dumps(golden["migrate"]), encoding="utf-8")
            (run_dir / "chunk").mkdir(parents=True)
            (run_dir / "chunk" / "report.json").write_text(json.dumps(golden["chunk_sweep"]), encoding="utf-8")
            (run_dir / "ep08").mkdir(parents=True)
            (run_dir / "ep08" / "report.json").write_text(json.dumps(golden["rsi_reports"]["ep08"]), encoding="utf-8")

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = cli.main(["audit-dir", "--dir", str(run_dir)])
            self.assertEqual(rc2, 0)
            drep = json.loads(buf2.getvalue())
            self.assertTrue(drep["passed"])
            self.assertGreaterEqual(drep["total_checks"], 8)
