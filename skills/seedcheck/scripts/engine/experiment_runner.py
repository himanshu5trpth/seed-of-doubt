"""Bounded multi-seed subprocess executor with isolation, timeout, resume, and crash accounting."""

from __future__ import annotations

import json
import math
import os
import platform
import re
import shlex
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys

from .determinism_scanner import detect_optional_packages
from .models import ProtocolManifest, SeedTrialRecord, TrialStatus


def collect_environment_snapshot() -> dict[str, Any]:
    """Collect Python, OS/CPU, and optional ML package metadata."""
    pkgs = detect_optional_packages()
    cuda_avail: bool | None = None
    if pkgs.get("torch"):
        try:
            import torch  # type: ignore

            cuda_avail = bool(torch.cuda.is_available())
        except Exception:
            cuda_avail = False
    return {
        "python_version": platform.python_version(),
        "os": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "optional_packages": pkgs,
        "torch_cuda_available": cuda_avail,
    }


def _split_command(cmd_str: str) -> list[str]:
    """Split a command template into argv tokens safely on Windows and POSIX."""
    if os.name == "nt":
        raw_tokens = shlex.split(cmd_str, posix=False)
        tokens: list[str] = []
        for tok in raw_tokens:
            if len(tok) >= 2 and ((tok[0] == tok[-1] == '"') or (tok[0] == tok[-1] == "'")):
                tok = tok[1:-1]
            tokens.append(tok)
    else:
        tokens = shlex.split(cmd_str, posix=True)

    if tokens and Path(tokens[0]).name.lower() in {"python", "python.exe", "python3", "python3.exe"}:
        tokens[0] = sys.executable
    return tokens


def _format_command(
    template: str,
    *,
    arm: str,
    seed: int,
    out_dir: Path,
    out_json: Path,
) -> str:
    return template.format(
        seed=seed,
        arm=arm,
        out_dir=str(out_dir),
        out_json=str(out_json),
    )


def _extract_numeric(val: Any) -> tuple[str, float | None]:
    if isinstance(val, bool):
        return TrialStatus.MISSING_METRIC, None
    if isinstance(val, (int, float)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return TrialStatus.NAN_METRIC, None
        return TrialStatus.OK, f
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"}:
            return TrialStatus.NAN_METRIC, None
        try:
            f = float(low)
            if math.isnan(f) or math.isinf(f):
                return TrialStatus.NAN_METRIC, None
            return TrialStatus.OK, f
        except ValueError:
            return TrialStatus.MISSING_METRIC, None
    return TrialStatus.MISSING_METRIC, None


def extract_metric(out_dir: Path, out_json: Path, stdout: str, metric_name: str) -> tuple[str, float | None, str]:
    """Extract target metric from JSON output files first, then stdout fallback."""
    json_candidates = [out_json, out_dir / "metrics.json", out_dir / "result.json"]
    seen: set[Path] = set()
    for jp in json_candidates:
        if jp in seen or not jp.is_file():
            continue
        seen.add(jp)
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as err:
            return TrialStatus.MISSING_METRIC, None, f"Failed to parse JSON {jp.name}: {err}"
        if isinstance(payload, dict):
            if metric_name in payload:
                status, val = _extract_numeric(payload[metric_name])
                note = "" if status == TrialStatus.OK else f"Non-finite metric '{metric_name}' in {jp.name}: {payload[metric_name]}"
                return status, val, note
            nested = payload.get("metrics")
            if isinstance(nested, dict) and metric_name in nested:
                status, val = _extract_numeric(nested[metric_name])
                note = "" if status == TrialStatus.OK else f"Non-finite metric '{metric_name}' in {jp.name}: {nested[metric_name]}"
                return status, val, note

    # Fallback 1: JSON lines in stdout
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict):
                if metric_name in obj:
                    return _extract_numeric(obj[metric_name])[0], _extract_numeric(obj[metric_name])[1], ""
                if isinstance(obj.get("metrics"), dict) and metric_name in obj["metrics"]:
                    st, val = _extract_numeric(obj["metrics"][metric_name])
                    return st, val, ""

    # Fallback 2: key=value or key: value
    pattern = re.compile(rf"\b{re.escape(metric_name)}\b\s*[:=]\s*([+-]?(?:nan|inf|infinity|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?))", re.IGNORECASE)
    matches = pattern.findall(stdout)
    if matches:
        st, val = _extract_numeric(matches[-1])
        note = "" if st == TrialStatus.OK else f"Non-finite metric '{metric_name}' in stdout: {matches[-1]}"
        return st, val, note

    return TrialStatus.MISSING_METRIC, None, f"Metric '{metric_name}' not found in {out_json.name} or stdout."


def run_protocol_trials(
    manifest: ProtocolManifest,
    *,
    work_cwd: Path | None = None,
    runs_dir: Path | None = None,
    resume: bool = False,
    dry_run: bool = False,
    max_runs_override: int | None = None,
    timeout_override: int | None = None,
) -> list[SeedTrialRecord]:
    """Execute bounded multi-seed trials across baseline and candidate arms."""
    arms: list[tuple[str, str]] = [("baseline", manifest.baseline_cmd)]
    if manifest.candidate_cmd.strip():
        arms.append(("candidate", manifest.candidate_cmd))

    planned_total = len(manifest.seeds) * len(arms)
    max_runs = max_runs_override if max_runs_override is not None else manifest.max_runs
    timeout_sec = timeout_override if timeout_override is not None else manifest.timeout_sec
    if planned_total > max_runs:
        raise ValueError(
            f"Run budget exceeded: {planned_total} planned runs > max_runs={max_runs}."
        )
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive.")

    cwd = (work_cwd or Path.cwd()).resolve()

    if dry_run:
        planned: list[SeedTrialRecord] = []
        base_dir = runs_dir or Path("<temp-isolated-runs>")
        for arm, cmd_tpl in arms:
            for seed in manifest.seeds:
                trial_dir = base_dir / arm / f"seed_{seed}"
                out_json = trial_dir / "metrics.json"
                cmd_str = _format_command(cmd_tpl, arm=arm, seed=seed, out_dir=trial_dir, out_json=out_json)
                planned.append(
                    SeedTrialRecord(
                        arm=arm,
                        seed=seed,
                        status="NOT_RUN",
                        metric_name=manifest.metric,
                        command=cmd_str,
                        output_dir=str(trial_dir),
                    )
                )
        return planned

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    if runs_dir is None:
        temp_ctx = tempfile.TemporaryDirectory(prefix="seedcheck-runs-")
        root_runs = Path(temp_ctx.name)
    else:
        root_runs = runs_dir.resolve()
        root_runs.mkdir(parents=True, exist_ok=True)

    trials: list[SeedTrialRecord] = []
    abort_now = False

    try:
        for arm, cmd_tpl in arms:
            if abort_now:
                break
            for seed in manifest.seeds:
                trial_dir = root_runs / arm / f"seed_{seed}"
                trial_dir.mkdir(parents=True, exist_ok=True)
                out_json = trial_dir / "metrics.json"
                trial_meta_path = trial_dir / "trial.json"
                cmd_str = _format_command(cmd_tpl, arm=arm, seed=seed, out_dir=trial_dir, out_json=out_json)

                if resume and trial_meta_path.is_file():
                    try:
                        saved = json.loads(trial_meta_path.read_text(encoding="utf-8"))
                        saved_trial = saved.get("trial", {})
                        if (
                            saved.get("protocol_hash") == manifest.protocol_hash
                            and saved_trial.get("status") == TrialStatus.OK
                            and saved_trial.get("metric_name") == manifest.metric
                        ):
                            trials.append(SeedTrialRecord.from_dict(saved_trial))
                            continue
                    except Exception:
                        pass

                argv = _split_command(cmd_str)
                env = os.environ.copy()
                env["PYTHONHASHSEED"] = str(seed)
                env["SEEDCHECK_SEED"] = str(seed)
                env["SEEDCHECK_ARM"] = arm
                env["SEEDCHECK_OUT_DIR"] = str(trial_dir)
                env["SEEDCHECK_OUT_JSON"] = str(out_json)

                started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                t0 = time.monotonic()

                try:
                    proc = subprocess.run(
                        argv,
                        cwd=str(cwd),
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=timeout_sec,
                        check=False,
                    )
                    dur = round(time.monotonic() - t0, 4)
                    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    stdout = proc.stdout or ""
                    stderr = proc.stderr or ""
                    if proc.returncode != 0:
                        record = SeedTrialRecord(
                            arm=arm,
                            seed=seed,
                            status=TrialStatus.FAILED_NONZERO,
                            metric_name=manifest.metric,
                            metric_value=None,
                            returncode=proc.returncode,
                            duration_sec=dur,
                            command=cmd_str,
                            output_dir=str(trial_dir),
                            error_excerpt=(stderr.strip() or stdout.strip())[:400],
                            stdout_excerpt=stdout.strip()[:240],
                            started_at=started_at,
                            finished_at=finished_at,
                        )
                    else:
                        m_status, m_val, m_note = extract_metric(trial_dir, out_json, stdout, manifest.metric)
                        record = SeedTrialRecord(
                            arm=arm,
                            seed=seed,
                            status=m_status,
                            metric_name=manifest.metric,
                            metric_value=m_val,
                            returncode=proc.returncode,
                            duration_sec=dur,
                            command=cmd_str,
                            output_dir=str(trial_dir),
                            error_excerpt=m_note[:400],
                            stdout_excerpt=stdout.strip()[:240],
                            started_at=started_at,
                            finished_at=finished_at,
                        )
                except subprocess.TimeoutExpired as err:
                    dur = round(time.monotonic() - t0, 4)
                    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    record = SeedTrialRecord(
                        arm=arm,
                        seed=seed,
                        status=TrialStatus.TIMEOUT,
                        metric_name=manifest.metric,
                        metric_value=None,
                        returncode=None,
                        duration_sec=dur,
                        command=cmd_str,
                        output_dir=str(trial_dir),
                        error_excerpt=f"Process timed out after {timeout_sec}s: {err}",
                        started_at=started_at,
                        finished_at=finished_at,
                    )
                except OSError as err:
                    dur = round(time.monotonic() - t0, 4)
                    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
                    record = SeedTrialRecord(
                        arm=arm,
                        seed=seed,
                        status=TrialStatus.FAILED_NONZERO,
                        metric_name=manifest.metric,
                        metric_value=None,
                        returncode=-1,
                        duration_sec=dur,
                        command=cmd_str,
                        output_dir=str(trial_dir),
                        error_excerpt=f"Failed to launch command: {err}",
                        started_at=started_at,
                        finished_at=finished_at,
                    )

                trials.append(record)
                if runs_dir is not None:
                    trial_meta_path.write_text(
                        json.dumps(
                            {
                                "protocol_hash": manifest.protocol_hash,
                                "trial": record.to_dict(),
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )

                if record.status != TrialStatus.OK and manifest.failure_policy == "abort_on_crash":
                    abort_now = True
                    break
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    return trials


def load_trials_from_path(path: Path, *, default_arm: str | None = None, metric_name: str = "accuracy") -> list[SeedTrialRecord]:
    """Load SeedTrialRecord objects from a JSON ledger file or directory of trial.json/metrics.json files."""
    if not path.exists():
        raise FileNotFoundError(f"Runs path not found: {path}")

    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "trials" in data:
            return [SeedTrialRecord.from_dict(t) for t in data["trials"]]
        if isinstance(data, list):
            return [SeedTrialRecord.from_dict(t) for t in data]
        raise ValueError(f"Unrecognized runs JSON structure in {path}")

    records: list[SeedTrialRecord] = []
    # 1. Look for trial.json files recursively
    trial_files = sorted(path.rglob("trial.json"))
    if trial_files:
        for tf in trial_files:
            payload = json.loads(tf.read_text(encoding="utf-8"))
            raw = payload.get("trial", payload)
            rec = SeedTrialRecord.from_dict(raw)
            rec.precomputed = True
            records.append(rec)
        return records

    # 2. Look for <arm>/seed_<n>.json or seed_<n>/metrics.json
    json_files = sorted(p for p in path.rglob("*.json") if p.name != "protocol.seedcheck.json")
    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "arm" in payload and "seed" in payload and "status" in payload:
            rec = SeedTrialRecord.from_dict(payload)
            rec.precomputed = True
            records.append(rec)
            continue
        if isinstance(payload, dict) and "seed" in payload:
            seed = int(payload["seed"])
            arm = str(payload.get("arm") or default_arm or jf.parent.name)
            if arm not in ("baseline", "candidate"):
                arm = default_arm or ("candidate" if "candidate" in str(jf) else "baseline")
            m_name = str(payload.get("metric", metric_name))
            raw_val = payload.get(m_name, payload.get("value"))
            st, val = _extract_numeric(raw_val)
            records.append(
                SeedTrialRecord(
                    arm=arm,
                    seed=seed,
                    status=st,
                    metric_name=m_name,
                    metric_value=val,
                    returncode=0 if st == TrialStatus.OK else 1,
                    output_dir=str(jf.parent),
                    precomputed=True,
                )
            )
    return records
