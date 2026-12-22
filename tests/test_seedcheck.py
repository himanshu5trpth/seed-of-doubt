"""Comprehensive unit tests for Seed of Doubt (`seedcheck`), zero-dependency core."""

from __future__ import annotations

import csv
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
from engine.models import SeedTrialRecord, SeedcheckReport, Status, TrialStatus  # noqa: E402
from engine.protocol_manifest import (  # noqa: E402
    check_protocol_amendments,
    create_protocol,
    load_protocol,
    save_protocol,
)
from engine.stability_analyzer import (  # noqa: E402
    analyze_stability,
    render_csv,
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
    def _scan_source(self, source: str) -> dict[str, object]:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "experiment.py"
            script.write_text(source, encoding="utf-8")
            return {finding.rule_id: finding for finding in scan_script(script).findings}

    def test_annotated_seed_defaults(self) -> None:
        for name in ("seed", "RANDOM_SEED", "default_seed"):
            with self.subTest(name=name):
                findings = self._scan_source(f"{name}: int = 42\n")
                self.assertEqual(findings["DET-08"].status, Status.WARNING)
        for source in ("seed: int", "seed: int = 7", "other: int = 42"):
            with self.subTest(source=source):
                self.assertEqual(self._scan_source(source)["DET-08"].status, Status.PASS)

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

    def test_hugging_face_seed_import_forms(self) -> None:
        cases = {
            "accelerate module": "import accelerate.utils\naccelerate.utils.set_seed(42)",
            "accelerate module alias": "import accelerate as acc\nacc.utils.set_seed(42)",
            "accelerate submodule alias": "import accelerate.utils as au\nau.set_seed(42)",
            "accelerate from utils": "from accelerate import utils as u\nu.set_seed(42)",
            "accelerate direct": "from accelerate.utils import set_seed\nset_seed(42)",
            "accelerate direct alias": "from accelerate.utils import set_seed as hf_seed\nhf_seed(42)",
            "accelerate random submodule": "import accelerate.utils.random as ar\nar.set_seed(42)",
            "transformers module": "import transformers\ntransformers.set_seed(42)",
            "transformers module alias": "import transformers as tr\ntr.set_seed(42)",
            "transformers direct": "from transformers import set_seed\nset_seed(42)",
            "transformers direct alias": "from transformers import set_seed as hf_seed\nhf_seed(42)",
            "transformers submodule alias": "import transformers.trainer_utils as tu\ntu.set_seed(42)",
        }
        for label, source in cases.items():
            with self.subTest(label=label):
                findings = self._scan_source(f"import torch\ntorch.cuda.is_available()\n{source}\n")
                self.assertEqual(findings["DET-02"].status, Status.PASS)
                self.assertEqual(findings["DET-03"].status, Status.PASS)

    def test_lightning_workers_true_guards_dataloaders(self) -> None:
        seed_forms = {
            "lightning module": "import lightning.pytorch\nlightning.pytorch.seed_everything",
            "lightning alias": "import lightning.pytorch as lp\nlp.seed_everything",
            "lightning direct alias": "from lightning.pytorch import seed_everything as se\nse",
            "lightning root": "import lightning\nlightning.seed_everything",
            "lightning root direct": "from lightning import seed_everything\nseed_everything",
            "legacy module": "import pytorch_lightning as pl\npl.seed_everything",
            "legacy direct": "from pytorch_lightning import seed_everything as se\nse",
            "unqualified fallback": "\nseed_everything",
            "pl fallback": "\npl.seed_everything",
        }
        loaders = {
            "plain": "from torch.utils.data import DataLoader\nDataLoader(ds)",
            "shuffled": "from torch.utils.data import DataLoader\nDataLoader(ds, shuffle=True)",
            "direct alias": "from torch.utils.data import DataLoader as DL\nDL(ds, shuffle=True)",
            "data alias": "from torch.utils import data\ndata.DataLoader(ds, shuffle=True)",
        }
        for seed_label, seed_form in seed_forms.items():
            import_line, call_name = seed_form.split("\n")
            for loader_label, loader_source in loaders.items():
                with self.subTest(seed=seed_label, loader=loader_label):
                    source = f"import torch\n{import_line}\n{loader_source}\n{call_name}(42, workers=True)\n"
                    findings = self._scan_source(source)
                    for rule_id in ("DET-02", "DET-03", "DET-04"):
                        self.assertEqual(findings[rule_id].status, Status.PASS)

    def test_lightning_workers_required_only_with_dataloader(self) -> None:
        worker_forms = {
            "omitted": "lp.seed_everything(42)",
            "false": "lp.seed_everything(42, workers=False)",
            "variable": "lp.seed_everything(42, workers=flag)",
            "positional false": "lp.seed_everything(42, False)",
            "one of two calls": "lp.seed_everything(42, workers=True)\nlp.seed_everything(101)",
        }
        for label, call in worker_forms.items():
            with self.subTest(label=label, dataloader=True):
                source = f"import lightning.pytorch as lp\nfrom torch.utils.data import DataLoader\nDataLoader(ds)\n{call}\n"
                findings = self._scan_source(source)
                self.assertEqual(findings["DET-04"].status, Status.WARNING)
                if label == "variable":
                    self.assertIn("non-literal", findings["DET-04"].detail)
            if label in {"omitted", "false"}:
                with self.subTest(label=label, dataloader=False):
                    source = f"import lightning.pytorch as lp\nlp.seed_everything(42{', workers=False' if label == 'false' else ''})\n"
                    findings = self._scan_source(source)
                    self.assertEqual(findings["DET-04"].status, Status.PASS)

    def test_lightning_positional_workers_true(self) -> None:
        source = "import lightning.pytorch as lp\nfrom torch.utils.data import DataLoader\nlp.seed_everything(42, True)\nDataLoader(ds, shuffle=True)\n"
        findings = self._scan_source(source)
        self.assertEqual(findings["DET-04"].status, Status.PASS)

    def test_hugging_face_seed_does_not_require_workers(self) -> None:
        for seed_source in ("import accelerate.utils\naccelerate.utils.set_seed(42)",
                            "import transformers\ntransformers.set_seed(42)"):
            for shuffle, expected in ((False, Status.PASS), (True, Status.WARNING)):
                with self.subTest(seed=seed_source, shuffle=shuffle):
                    source = f"from torch.utils.data import DataLoader\n{seed_source}\nDataLoader(ds{', shuffle=True' if shuffle else ''})\n"
                    findings = self._scan_source(source)
                    self.assertEqual(findings["DET-04"].status, expected)

    def test_unrelated_set_seed_calls_do_not_count(self) -> None:
        calls = ("sampler.set_seed(epoch)", "obj.set_seed(42)", "set_seed(42)",
                 "from unrelated import set_seed\nset_seed(42)",
                 "import unrelated as pl\npl.seed_everything(42)",
                 "from unrelated import seed_everything\nseed_everything(42)")
        for call in calls:
            with self.subTest(call=call):
                source = f"import random, numpy as np, torch\nrandom.random()\nnp.random.random()\n{call}\n"
                findings = self._scan_source(source)
                self.assertEqual(findings["DET-02"].status, Status.FAIL)
                self.assertEqual(findings["DET-03"].status, Status.FAIL)

    def test_tensorflow_seed_does_not_claim_cuda_seeding(self) -> None:
        source = "import torch, tensorflow as tf\ntorch.cuda.is_available()\ntf.random.set_seed(42)\n"
        findings = self._scan_source(source)
        self.assertEqual(findings["DET-03"].status, Status.WARNING)

    def test_import_resolution_is_scope_aware(self) -> None:
        negative_cases = {
            "local import does not seed module call": (
                "def helper():\n"
                "    from transformers import set_seed\n"
                "set_seed(42)\n"
            ),
            "local import does not leak to sibling function": (
                "def a():\n"
                "    from transformers import set_seed\n"
                "def b():\n"
                "    set_seed(42)\n"
            ),
            "parameter shadows module import": (
                "from transformers import set_seed\n"
                "def run(set_seed):\n"
                "    set_seed(42)\n"
            ),
            "local def shadows module import": (
                "from transformers import set_seed\n"
                "def run():\n"
                "    def set_seed(x):\n"
                "        return x\n"
                "    set_seed(42)\n"
            ),
            "class body import does not leak to method": (
                "class Runner:\n"
                "    from transformers import set_seed\n"
                "    def run(self):\n"
                "        set_seed(42)\n"
            ),
            "class body import does not leak to module": (
                "class Runner:\n"
                "    from transformers import set_seed\n"
                "set_seed(42)\n"
            ),
        }
        for label, body in negative_cases.items():
            with self.subTest(case=label):
                source = f"import random, numpy as np, torch\nrandom.random()\nnp.random.random()\n{body}"
                findings = self._scan_source(source)
                self.assertEqual(findings["DET-02"].status, Status.FAIL)
                self.assertEqual(findings["DET-03"].status, Status.FAIL)

        positive_cases = {
            "local import used in same function": (
                "def train():\n"
                "    from transformers import set_seed\n"
                "    set_seed(42)\n"
            ),
            "module import used in function": (
                "from transformers import set_seed\n"
                "def train():\n"
                "    set_seed(42)\n"
            ),
            "module import used in nested function": (
                "def outer():\n"
                "    from accelerate.utils import set_seed as hf_seed\n"
                "    def inner():\n"
                "        hf_seed(42)\n"
            ),
        }
        for label, body in positive_cases.items():
            with self.subTest(case=label):
                source = f"import random, numpy as np, torch\ntorch.cuda.is_available()\nrandom.random()\nnp.random.random()\n{body}"
                findings = self._scan_source(source)
                self.assertEqual(findings["DET-02"].status, Status.PASS)
                self.assertEqual(findings["DET-03"].status, Status.PASS)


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
    def test_csv_keeps_failed_trials_and_quotes_metric_names(self) -> None:
        metric = 'loss, "validation"'
        report = SeedcheckReport(
            timestamp="", mode="run", overall_status=Status.FAIL,
            trials=[
                SeedTrialRecord("baseline", 42, TrialStatus.FAILED_NONZERO, metric,
                                duration_sec=1.25, returncode=7),
                SeedTrialRecord("candidate", 42, TrialStatus.NAN_METRIC, metric, returncode=0),
            ],
        )
        rows = list(csv.reader(io.StringIO(render_csv(report))))
        self.assertEqual(rows, [
            ["arm", "seed", "status", "metric_name", "metric_value",
             "paired_delta", "duration_sec", "returncode"],
            ["baseline", "42", "FAILED_NONZERO", metric, "", "", "1.25", "7"],
            ["candidate", "42", "NAN_METRIC", metric, "", "", "0.0", "0"],
        ])

    def test_demo_csv_matches_json_ledger(self) -> None:
        code, output = _run_cli(["demo", "--dry-run", "--format", "csv"])
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(output)))
        _, json_output = _run_cli(["demo", "--dry-run", "--format", "json"])
        ledger = json.loads(json_output)
        deltas = ledger["comparison"]["paired_deltas"]
        self.assertTrue(deltas)
        self.assertEqual(len(rows), len(ledger["trials"]))
        for row, trial in zip(rows, ledger["trials"]):
            with self.subTest(arm=trial["arm"], seed=trial["seed"]):
                self.assertEqual(row["arm"], trial["arm"])
                self.assertEqual(int(row["seed"]), trial["seed"])
                self.assertEqual(float(row["metric_value"]), trial["metric_value"])
                expected = deltas.get(row["seed"], "") if row["arm"] == "candidate" else ""
                self.assertEqual(row["paired_delta"], str(expected))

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
