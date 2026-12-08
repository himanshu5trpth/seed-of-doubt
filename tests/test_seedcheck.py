"""Comprehensive unit tests for Seed of Doubt (`seedcheck`), zero-dependency core."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT_DIR = TESTS_DIR.parent

# Support running from either gh/tests or seed-of-doubt/tests
if (ROOT_DIR / "seed-of-doubt" / "scripts" / "seedcheck.py").is_file():
    SCRIPTS_DIR = ROOT_DIR / "seed-of-doubt" / "scripts"
elif (ROOT_DIR / "src" / "seedcheck.py").is_file():
    SCRIPTS_DIR = ROOT_DIR / "src"
else:
    SCRIPTS_DIR = ROOT_DIR / "skills" / "seedcheck" / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import seedcheck  # noqa: E402
from engine.determinism_scanner import scan_script  # noqa: E402
from engine.experiment_runner import run_protocol_trials  # noqa: E402
from engine.models import Status, TrialStatus  # noqa: E402
from engine.protocol_manifest import (  # noqa: E402
    check_protocol_amendments,
    create_protocol,
    load_protocol,
    save_protocol,
)
from engine.stability_analyzer import (  # noqa: E402
    analyze_stability,
    render_html_ledger,
    render_latex,
)

EXAMPLES_DIR = ROOT_DIR / "examples" / "lucky-seed-42"
RUN_EXP = EXAMPLES_DIR / "run_experiment.py"
LEAKY_PY = EXAMPLES_DIR / "leaky_train.py"
PROTO_JSON = EXAMPLES_DIR / "protocol.seedcheck.json"
PRECOMPUTED_LEDGER = EXAMPLES_DIR / "precomputed_runs" / "mirage_ledger.json"


def _run_cli(args: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = seedcheck.main(args)
    return code, buf.getvalue()


class TestDeterminismScanner(unittest.TestCase):
    def test_leaky_script_flags_hazards_without_mutation(self) -> None:
        before_bytes = LEAKY_PY.read_bytes()
        audit = scan_script(LEAKY_PY)
        after_bytes = LEAKY_PY.read_bytes()
        self.assertEqual(before_bytes, after_bytes)
        self.assertEqual(audit.overall_status, Status.FAIL)
        by_id = {f.rule_id: f for f in audit.findings}
        self.assertEqual(by_id["DET-02"].status, Status.FAIL)
        self.assertEqual(by_id["DET-03"].status, Status.FAIL)
        self.assertEqual(by_id["DET-04"].status, Status.FAIL)
        self.assertEqual(by_id["DET-05"].status, Status.FAIL)

    def test_clean_seeded_script_passes_seeding_and_metrics(self) -> None:
        audit = scan_script(RUN_EXP)
        by_id = {f.rule_id: f for f in audit.findings}
        self.assertEqual(by_id["DET-01"].status, Status.PASS)
        self.assertEqual(by_id["DET-02"].status, Status.PASS)
        self.assertEqual(by_id["DET-04"].status, Status.PASS)
        self.assertEqual(by_id["DET-07"].status, Status.PASS)
        self.assertEqual(by_id["DET-03"].status, Status.NOT_RUN)

    def test_missing_script_returns_unknown(self) -> None:
        audit = scan_script(ROOT_DIR / "does_not_exist_12345.py")
        self.assertEqual(audit.overall_status, Status.UNKNOWN)


class TestProtocolManifest(unittest.TestCase):
    def test_sha256_seal_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "protocol.seedcheck.json"
            m = create_protocol(
                name="tamper-test",
                seeds=[42, 101, 202, 303, 404],
                metric="accuracy",
                direction="higher",
                baseline_cmd="python run.py --seed {seed}",
                candidate_cmd="python run.py --cand --seed {seed}",
                max_runs=10,
            )
            save_protocol(m, p)
            loaded = load_protocol(p)
            self.assertEqual(loaded.verification_status, "SEALED")

            # Tamper with seeds post-hoc without updating hash
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw["seeds"] = [42, 101]
            p.write_text(json.dumps(raw, indent=2), encoding="utf-8")

            tampered = load_protocol(p)
            self.assertEqual(tampered.verification_status, "PROTOCOL_AMENDED")
            self.assertTrue(tampered.amendment_reasons)

            code, out = _run_cli(["run", "--protocol", str(p), "--format", "json"])
            self.assertEqual(code, 1)
            rep = json.loads(out)
            self.assertEqual(rep["protocol"]["verification_status"], "PROTOCOL_AMENDED")
            self.assertEqual(rep["overall_status"], Status.FAIL)

    def test_cli_override_and_budget_cap(self) -> None:
        with self.assertRaises(ValueError):
            create_protocol(
                name="over-budget",
                seeds=[42, 101, 202, 303, 404],
                baseline_cmd="echo {seed}",
                candidate_cmd="echo {seed}",
                max_runs=4,
            )

        manifest = load_protocol(PROTO_JSON)
        status, reasons = check_protocol_amendments(manifest, cli_seeds=[42, 101])
        self.assertEqual(status, "PROTOCOL_AMENDED")
        self.assertIn("differs from locked protocol seeds", reasons[0])


class TestMultiSeedExecutionAndMirage(unittest.TestCase):
    def test_demo_live_detects_seed42_mirage(self) -> None:
        code_ok, out = _run_cli(["demo", "--format", "json"])
        self.assertEqual(code_ok, 0)
        rep = json.loads(out)
        self.assertEqual(rep["mode"], "demo_live")
        self.assertEqual(rep["overall_status"], Status.FAIL)
        self.assertTrue(rep["comparison"]["rank_flip_detected"])
        self.assertEqual(rep["comparison"]["verdict_label"], "SEED-42 MIRAGE")
        self.assertTrue(rep["comparison"]["lucky_seed_candidate_wins"])
        self.assertLess(rep["comparison"]["mean_delta"], 0.0)
        self.assertLess(rep["comparison"]["median_delta"], 0.0)

        code_fail, _ = _run_cli(["demo", "--fail-on-flip", "--quiet"])
        self.assertEqual(code_fail, 1)

    def test_genuine_improvement_passes_fail_on_flip(self) -> None:
        base_cmd = f'"{sys.executable}" "{RUN_EXP}" --arm baseline --seed {{seed}} --out {{out_json}}'
        cand_cmd = f'"{sys.executable}" "{RUN_EXP}" --arm stable_candidate --seed {{seed}} --out {{out_json}}'
        code, out = _run_cli([
            "run",
            "--seeds", "42,101,202,303,404",
            "--metric", "accuracy",
            "--direction", "higher",
            "--baseline-cmd", base_cmd,
            "--candidate-cmd", cand_cmd,
            "--fail-on-flip",
            "--format", "json",
        ])
        self.assertEqual(code, 0)
        rep = json.loads(out)
        self.assertEqual(rep["overall_status"], Status.PASS)
        self.assertFalse(rep["comparison"]["rank_flip_detected"])
        self.assertEqual(rep["comparison"]["verdict_label"], "VERIFIED GAIN")
        self.assertEqual(rep["comparison"]["wins"], 5)
        self.assertEqual(rep["comparison"]["losses"], 0)
        self.assertGreater(rep["comparison"]["mean_delta"], 0.02)

    def test_crashed_seed_never_dropped(self) -> None:
        base_cmd = f'"{sys.executable}" "{RUN_EXP}" --arm baseline --seed {{seed}} --out {{out_json}}'
        cand_cmd = f'"{sys.executable}" "{RUN_EXP}" --arm stable_candidate --seed {{seed}} --out {{out_json}} --crash-seed 202'
        code, out = _run_cli([
            "run",
            "--seeds", "42,101,202,303,404",
            "--metric", "accuracy",
            "--direction", "higher",
            "--baseline-cmd", base_cmd,
            "--candidate-cmd", cand_cmd,
            "--fail-on-flip",
            "--format", "json",
        ])
        self.assertEqual(code, 1)
        rep = json.loads(out)
        self.assertEqual(rep["overall_status"], Status.FAIL)
        cand_sum = rep["comparison"]["candidate"]
        self.assertEqual(cand_sum["planned_count"], 5)
        self.assertEqual(cand_sum["ok_count"], 4)
        self.assertEqual(cand_sum["failed_count"], 1)
        self.assertEqual(cand_sum["crash_counts"][TrialStatus.FAILED_NONZERO], 1)
        crashed = [t for t in rep["trials"] if t["arm"] == "candidate" and t["seed"] == 202][0]
        self.assertEqual(crashed["status"], TrialStatus.FAILED_NONZERO)

    def test_nan_and_timeout_recorded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nan_script = Path(tmp) / "nan_or_slow.py"
            nan_script.write_text(
                "import argparse, json, time\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--seed', type=int, required=True)\n"
                "p.add_argument('--out', required=True)\n"
                "a = p.parse_args()\n"
                "if a.seed == 101:\n"
                "    time.sleep(3)\n"
                "val = float('nan') if a.seed == 42 else 0.9\n"
                "open(a.out, 'w').write(json.dumps({'accuracy': val if val == val else 'nan'}))\n",
                encoding="utf-8",
            )
            m = create_protocol(
                name="nan-timeout",
                seeds=[42, 101],
                metric="accuracy",
                direction="higher",
                baseline_cmd=f'"{sys.executable}" "{nan_script}" --seed {{seed}} --out {{out_json}}',
                timeout_sec=1,
                max_runs=4,
            )
            trials = run_protocol_trials(m)
            by_seed = {t.seed: t for t in trials}
            self.assertEqual(by_seed[42].status, TrialStatus.NAN_METRIC)
            self.assertEqual(by_seed[101].status, TrialStatus.TIMEOUT)

    def test_resume_skips_completed_trials(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs"
            marker_script = Path(tmp) / "count_runs.py"
            log_file = Path(tmp) / "calls.txt"
            marker_script.write_text(
                "import argparse, json\n"
                "from pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('--seed', type=int, required=True)\n"
                "p.add_argument('--out', required=True)\n"
                "a = p.parse_args()\n"
                f"with open(r'{log_file}', 'a') as fh: fh.write(str(a.seed) + '\\n')\n"
                "Path(a.out).write_text(json.dumps({'accuracy': 0.85}))\n",
                encoding="utf-8",
            )
            m = create_protocol(
                name="resume-check",
                seeds=[42, 101, 202],
                metric="accuracy",
                direction="higher",
                baseline_cmd=f'"{sys.executable}" "{marker_script}" --seed {{seed}} --out {{out_json}}',
                max_runs=6,
            )
            # Run first time cleanly
            trials1 = run_protocol_trials(m, runs_dir=runs_dir, resume=False)
            self.assertEqual(len(trials1), 3)
            # Delete seed 202 trial.json to simulate interruption before 202
            (runs_dir / "baseline" / "seed_202" / "trial.json").unlink()
            log_file.write_text("", encoding="utf-8")

            trials2 = run_protocol_trials(m, runs_dir=runs_dir, resume=True)
            self.assertEqual(len(trials2), 3)
            executed = log_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(executed, ["202"])


class TestReportersAndCLI(unittest.TestCase):
    def test_dry_run_precomputed_and_latex_html_exports(self) -> None:
        code, out = _run_cli(["demo", "--dry-run", "--format", "latex"])
        self.assertEqual(code, 0)
        self.assertIn("\\begin{tabular}", out)
        self.assertIn("\\toprule", out)
        self.assertIn("SEED-42 MIRAGE", out)

        with tempfile.TemporaryDirectory() as tmp:
            html_out = Path(tmp) / "ledger.html"
            code_h, msg_h = _run_cli([
                "compare",
                str(PRECOMPUTED_LEDGER),
                "--protocol",
                str(PROTO_JSON),
                "--format",
                "html",
                "--output",
                str(html_out),
                "--dry-run",
            ])
            self.assertEqual(code_h, 0)
            self.assertIn("[dry-run] Would write", msg_h)
            self.assertFalse(html_out.exists())

            code_real, _ = _run_cli([
                "compare",
                str(PRECOMPUTED_LEDGER),
                "--protocol",
                str(PROTO_JSON),
                "--format",
                "html",
                "--output",
                str(html_out),
            ])
            self.assertEqual(code_real, 0)
            html_txt = html_out.read_text(encoding="utf-8")
            self.assertIn("Predeclared Seed Ledger", html_txt)
            self.assertIn("<svg", html_txt)
            self.assertIn("seed=42", html_txt)

    def test_compare_catches_cherry_picked_missing_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            subset = Path(tmp) / "subset.json"
            data = json.loads(PRECOMPUTED_LEDGER.read_text(encoding="utf-8"))
            # Drop losing candidate seed 202 post-hoc
            data["trials"] = [t for t in data["trials"] if not (t["arm"] == "candidate" and t["seed"] == 202)]
            subset.write_text(json.dumps(data, indent=2), encoding="utf-8")

            code, out = _run_cli([
                "compare",
                str(subset),
                "--protocol",
                str(PROTO_JSON),
                "--format",
                "json",
            ])
            self.assertEqual(code, 1)
            rep = json.loads(out)
            self.assertEqual(rep["protocol"]["verification_status"], "PROTOCOL_AMENDED")

    def test_cli_utilities_and_subcommands(self) -> None:
        code_doc, doc_out = _run_cli(["doctor", "--format", "json"])
        self.assertEqual(code_doc, 0)
        self.assertTrue(json.loads(doc_out)["zero_dependency_core"])

        code_det, det_out = _run_cli(["determinism", str(LEAKY_PY), "--quiet"])
        self.assertEqual(code_det, 0)
        self.assertIn("[FAIL]", det_out)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg_path.write_text(json.dumps({"format": "markdown"}), encoding="utf-8")
            code_md, md_out = _run_cli(["demo", "--dry-run", "--config", str(cfg_path)])
            self.assertEqual(code_md, 0)
            self.assertIn("## Paired Seed-by-Seed Ledger", md_out)

            # Report re-render from saved JSON
            rep_json = Path(tmp) / "rep.json"
            _, json_out = _run_cli(["demo", "--dry-run", "--format", "json"])
            rep_json.write_text(json_out, encoding="utf-8")
            code_rep, tex_out = _run_cli(["report", str(rep_json), "--format", "latex"])
            self.assertEqual(code_rep, 0)
            self.assertIn("\\begin{table}", tex_out)

            # install-host
            ws = Path(tmp) / "ws"
            ws.mkdir()
            code_inst, _ = _run_cli(["install-host", "antigravity", "--workspace", str(ws)])
            self.assertEqual(code_inst, 0)
            self.assertTrue((ws / ".agents" / "skills" / "seedcheck" / "SKILL.md").is_file())


if __name__ == "__main__":
    unittest.main()
