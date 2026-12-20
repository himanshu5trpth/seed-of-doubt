#!/usr/bin/env python3
"""Seed of Doubt (`seedcheck`) — Pre-registered multi-seed stability & determinism auditor."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from engine.determinism_scanner import detect_optional_packages, scan_script
from engine.experiment_runner import (
    collect_environment_snapshot,
    load_trials_from_path,
    run_protocol_trials,
)
from engine.models import (
    ALIAS,
    ArmSummary,
    ComparisonSummary,
    DEFAULT_SEEDS,
    DeterminismAudit,
    DeterminismFinding,
    PROJECT_NAME,
    ProtocolManifest,
    SeedTrialRecord,
    SeedcheckReport,
    Status,
    VERSION,
)
from engine.protocol_manifest import (
    check_protocol_amendments,
    create_protocol,
    load_protocol,
    parse_seeds,
    save_protocol,
)
from engine.stability_analyzer import (
    analyze_stability,
    render_csv,
    render_html_ledger,
    render_json,
    render_latex,
    render_markdown,
    render_terminal,
)

HOST_TARGETS = {
    "claude": Path(".claude") / "skills" / "seedcheck",
    "antigravity": Path(".agents") / "skills" / "seedcheck",
    "codex": Path(".codex") / "skills" / "seedcheck",
    "cursor": Path(".cursor") / "skills" / "seedcheck",
}


def _find_example_dir() -> Path | None:
    candidates = [
        SCRIPT_DIR.parent.parent / "examples" / "lucky-seed-42",
        SCRIPT_DIR.parent / "examples" / "lucky-seed-42",
        SCRIPT_DIR.parent.parent.parent / "examples" / "lucky-seed-42",
    ]
    for cand in candidates:
        if (cand / "run_experiment.py").is_file():
            return cand
    return None


def _find_skill_source() -> Path:
    candidates = [
        Path.cwd() / "skills" / "seedcheck",
        SCRIPT_DIR.parent,
        SCRIPT_DIR.parent.parent / "skills" / "seedcheck",
    ]
    for parent in SCRIPT_DIR.parents:
        candidates.append(parent / "skills" / "seedcheck")
        candidates.append(parent / "skill")
    for cand in candidates:
        if (cand / "SKILL.md").is_file():
            return cand
    raise FileNotFoundError("Could not locate bundled SKILL.md directory.")


def _load_config(path_str: str | None) -> dict[str, Any]:
    if not path_str:
        return {}
    p = Path(path_str)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _write_or_print(text: str, output_path: str | None, *, dry_run: bool = False) -> None:
    if output_path:
        if dry_run:
            print(f"[dry-run] Would write {len(text)} bytes to {output_path}")
            return
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"Wrote report to {out}")
    else:
        sys.stdout.write(text)


def _render_report(report: SeedcheckReport, fmt: str, *, verbose: bool, quiet: bool) -> str:
    if fmt == "json":
        return render_json(report)
    if fmt == "csv":
        return render_csv(report)
    if fmt == "markdown":
        return render_markdown(report)
    if fmt == "html":
        return render_html_ledger(report)
    if fmt == "latex":
        return render_latex(report)
    return render_terminal(report, verbose=verbose, quiet=quiet)


def _add_common_flags(p: argparse.ArgumentParser, *, is_subparser: bool = False) -> None:
    sup = argparse.SUPPRESS
    p.add_argument("--script", metavar="FILE", default=sup if is_subparser else None, help="Python script to inspect statically for determinism hazards.")
    p.add_argument("--protocol", metavar="FILE", default=sup if is_subparser else None, help="Path to sealed protocol.seedcheck.json manifest.")
    p.add_argument("--seeds", metavar="LIST", default=sup if is_subparser else None, help="Comma-separated pre-registered seeds (e.g. 42,101,202,303,404).")
    p.add_argument("--metric", default=sup if is_subparser else None, help="Metric name to extract from JSON/stdout (default: accuracy).")
    p.add_argument("--direction", choices=["higher", "lower"], default=sup if is_subparser else None, help="Optimization direction for metric (higher or lower).")
    p.add_argument("--baseline-cmd", metavar="CMD", default=sup if is_subparser else None, help="Baseline command template using {seed} and {out_json}.")
    p.add_argument("--candidate-cmd", metavar="CMD", default=sup if is_subparser else None, help="Candidate command template using {seed} and {out_json}.")
    p.add_argument("--max-runs", type=int, default=sup if is_subparser else None, help="Budget cap on total planned subprocess executions.")
    p.add_argument("--timeout-sec", type=int, default=sup if is_subparser else None, help="Per-seed subprocess timeout in seconds.")
    p.add_argument("--runs-dir", metavar="DIR", default=sup if is_subparser else None, help="Directory for per-seed isolated outputs and resume checkpoints.")
    p.add_argument("--resume", action="store_true", default=sup if is_subparser else False, help="Reuse completed OK trials from --runs-dir instead of re-running.")
    p.add_argument("--fail-on-flip", action="store_true", default=sup if is_subparser else False, help="Exit with code 1 on Seed-42 mirage, crashes, or protocol amendments.")
    p.add_argument("--config", metavar="FILE", default=sup if is_subparser else None, help="Load JSON configuration defaults.")
    p.add_argument("--output", "-o", metavar="FILE", default=sup if is_subparser else None, help="Write report output to FILE instead of stdout.")
    p.add_argument(
        "--format",
        "-f",
        choices=["terminal", "json", "csv", "markdown", "html", "latex"],
        default=sup if is_subparser else None,
        help="Output format (default: terminal).",
    )
    p.add_argument("--verbose", "-v", action="store_true", default=sup if is_subparser else False, help="Show individual seed trials, AST fixes, and environment snapshot.")
    p.add_argument("--quiet", "-q", action="store_true", default=sup if is_subparser else False, help="Print one-line verdict summary only.")
    p.add_argument("--dry-run", action="store_true", default=sup if is_subparser else False, help="Plan or preview outputs without executing experiments or writing files.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ALIAS,
        description=(
            f"{PROJECT_NAME} v{VERSION} — Skeptical lab reviewer for ML/scientific experiments. "
            "Locks seed protocols with SHA-256 before execution, scans ASTs for determinism leaks, "
            "and catches Seed-42 mirages without hiding crashed runs."
        ),
    )
    parser.add_argument("--version", action="version", version=f"{PROJECT_NAME} ({ALIAS}) {VERSION}")
    _add_common_flags(parser, is_subparser=False)

    sub_common = argparse.ArgumentParser(add_help=False)
    _add_common_flags(sub_common, is_subparser=True)

    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", aliases=["determinism"], parents=[sub_common], help="Run read-only Python AST scan for seeding and split determinism hazards.")
    p_scan.add_argument("target", nargs="?", default=None, help="Path to Python experiment script.")

    p_plan = sub.add_parser("plan", parents=[sub_common], help="Seal a pre-registration protocol.seedcheck.json with SHA-256.")
    p_plan.add_argument("--name", default="seedcheck-experiment", help="Human-readable protocol name.")

    sub.add_parser("run", parents=[sub_common], help="Verify protocol seal and execute bounded multi-seed experiments.")

    p_cmp = sub.add_parser("compare", parents=[sub_common], help="Compare baseline vs candidate trials from a runs dir or ledger JSON.")
    p_cmp.add_argument("target", nargs="?", default=None, help="Runs directory or JSON ledger file.")
    p_cmp.add_argument("--baseline-dir", metavar="DIR", default=None, help="Baseline trial directory (if separate from --candidate-dir).")
    p_cmp.add_argument("--candidate-dir", metavar="DIR", default=None, help="Candidate trial directory (if separate from --baseline-dir).")

    p_rep = sub.add_parser("report", parents=[sub_common], help="Render an existing Seedcheck JSON report or runs dir into another format.")
    p_rep.add_argument("target", help="Path to saved seedcheck JSON report or runs directory.")

    sub.add_parser("demo", parents=[sub_common], help="Run the bundled Seed-42 mirage benchmark fixture (examples/lucky-seed-42/).")

    p_host = sub.add_parser("install-host", parents=[sub_common], help="Install portable /seedcheck skill into a workspace host.")
    p_host.add_argument("host", choices=sorted(HOST_TARGETS), help="Target AI host (claude, antigravity, codex, cursor).")
    p_host.add_argument("--workspace", default=".", help="Workspace directory path (default: .).")

    sub.add_parser("doctor", parents=[sub_common], help="Verify Python runtime, optional torch/numpy/sklearn, and bundled fixtures.")

    return parser


def _report_from_dict(data: dict[str, Any]) -> SeedcheckReport:
    proto = ProtocolManifest.from_dict(data["protocol"]) if data.get("protocol") else None
    det = None
    if data.get("determinism"):
        d = data["determinism"]
        det = DeterminismAudit(
            script_path=d.get("script_path", ""),
            overall_status=d.get("overall_status", Status.UNKNOWN),
            detected_seed_args=list(d.get("detected_seed_args", [])),
            detected_seed_calls=list(d.get("detected_seed_calls", [])),
            detected_frameworks=list(d.get("detected_frameworks", [])),
            metric_emissions=list(d.get("metric_emissions", [])),
            findings=[DeterminismFinding(**f) for f in d.get("findings", [])],
            summary_note=d.get("summary_note", ""),
        )
    trials = [SeedTrialRecord.from_dict(t) for t in data.get("trials", [])]
    comp = None
    if data.get("comparison"):
        c = data["comparison"]

        def _arm(ad: dict[str, Any]) -> ArmSummary:
            return ArmSummary(
                arm=ad["arm"],
                planned_count=int(ad["planned_count"]),
                ok_count=int(ad["ok_count"]),
                failed_count=int(ad["failed_count"]),
                crash_counts=dict(ad.get("crash_counts", {})),
                mean=ad.get("mean"),
                sd=ad.get("sd"),
                median=ad.get("median"),
                iqr=ad.get("iqr"),
                q1=ad.get("q1"),
                q3=ad.get("q3"),
                min_val=ad.get("min_val"),
                max_val=ad.get("max_val"),
                values_by_seed={int(k): float(v) for k, v in ad.get("values_by_seed", {}).items()},
            )

        comp = ComparisonSummary(
            metric=c["metric"],
            direction=c["direction"],
            lucky_seed=int(c["lucky_seed"]),
            baseline=_arm(c["baseline"]),
            candidate=_arm(c["candidate"]) if c.get("candidate") else None,
            paired_seeds=[int(s) for s in c.get("paired_seeds", [])],
            paired_deltas={int(k): float(v) for k, v in c.get("paired_deltas", {}).items()},
            raw_paired_deltas={int(k): float(v) for k, v in c.get("raw_paired_deltas", {}).items()},
            wins=int(c.get("wins", 0)),
            ties=int(c.get("ties", 0)),
            losses=int(c.get("losses", 0)),
            mean_delta=c.get("mean_delta"),
            median_delta=c.get("median_delta"),
            sd_delta=c.get("sd_delta"),
            lucky_seed_baseline=c.get("lucky_seed_baseline"),
            lucky_seed_candidate=c.get("lucky_seed_candidate"),
            lucky_seed_candidate_wins=c.get("lucky_seed_candidate_wins"),
            rank_flip_detected=bool(c.get("rank_flip_detected", False)),
            mirage_status=c.get("mirage_status", Status.UNKNOWN),
            mirage_reason=c.get("mirage_reason", ""),
            small_n_notice=c.get("small_n_notice", ""),
            verdict=c.get("verdict", Status.UNKNOWN),
            verdict_label=c.get("verdict_label", "UNKNOWN"),
            verdict_quip=c.get("verdict_quip", ""),
        )
    return SeedcheckReport(
        timestamp=data.get("timestamp", ""),
        mode=data.get("mode", "report"),
        overall_status=data.get("overall_status", Status.UNKNOWN),
        environment=dict(data.get("environment", {})),
        protocol=proto,
        determinism=det,
        trials=trials,
        comparison=comp,
        notes=list(data.get("notes", [])),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
    except (FileNotFoundError, json.JSONDecodeError) as err:
        sys.stderr.write(f"Configuration error: {err}\n")
        return 2

    cmd = args.command
    script_arg = args.script or cfg.get("script")
    protocol_arg = args.protocol or cfg.get("protocol")
    seeds_arg = args.seeds if args.seeds is not None else cfg.get("seeds")
    metric_arg = args.metric or cfg.get("metric")
    direction_arg = args.direction or cfg.get("direction")
    baseline_arg = args.baseline_cmd or cfg.get("baseline_cmd")
    candidate_arg = args.candidate_cmd or cfg.get("candidate_cmd")
    max_runs_arg = args.max_runs if args.max_runs is not None else cfg.get("max_runs")
    timeout_arg = args.timeout_sec if args.timeout_sec is not None else cfg.get("timeout_sec")
    runs_dir_arg = args.runs_dir or cfg.get("runs_dir")
    resume = bool(args.resume or cfg.get("resume", False))
    fail_on_flip = bool(args.fail_on_flip or cfg.get("fail_on_flip", False))
    fmt = (args.format or cfg.get("format") or "terminal").lower()
    output_path = args.output or cfg.get("output")
    verbose = bool(args.verbose or cfg.get("verbose", False))
    quiet = bool(args.quiet or cfg.get("quiet", False))
    dry_run = bool(args.dry_run)

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # 1. doctor
    if cmd == "doctor":
        ex_dir = _find_example_dir()
        pkgs = detect_optional_packages()
        info = {
            "tool": PROJECT_NAME,
            "alias": ALIAS,
            "version": VERSION,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "zero_dependency_core": True,
            "optional_packages": pkgs,
            "demo_fixture": str(ex_dir) if ex_dir else "missing",
        }
        if fmt == "json":
            _write_or_print(json.dumps(info, indent=2) + "\n", output_path, dry_run=dry_run)
        else:
            lines = [
                f"{PROJECT_NAME} ({ALIAS} v{VERSION}) Doctor",
                f"  Python            : {info['python']} ({platform.system()})",
                "  Zero-Dep Core     : OK (stdlib AST, SHA-256, subprocess, pure-Python stats)",
                f"  Optional PyTorch  : {pkgs['torch'] or 'not installed (static AST check active)'}",
                f"  Optional NumPy    : {pkgs['numpy'] or 'not installed (pure-Python stats active)'}",
                f"  Optional scikit   : {pkgs['sklearn'] or 'not installed (AST splitter scan active)'}",
                f"  Demo Fixture      : {info['demo_fixture']}",
            ]
            _write_or_print("\n".join(lines) + "\n", output_path, dry_run=dry_run)
        return 0

    # 2. install-host
    if cmd == "install-host":
        src = _find_skill_source()
        dest = Path(args.workspace).resolve() / HOST_TARGETS[args.host]
        if dry_run:
            print(f"[dry-run] Would copy {src} -> {dest}")
            return 0
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        print(f"Installed /seedcheck skill for {args.host} at {dest}")
        return 0

    # 3. scan / determinism
    if cmd in ("scan", "determinism"):
        target = args.target or script_arg
        if not target:
            sys.stderr.write("Error: provide a Python script path or --script FILE.\n")
            return 2
        det = scan_script(Path(target))
        report = SeedcheckReport(
            timestamp=now_iso,
            mode="scan_only",
            overall_status=det.overall_status,
            environment=collect_environment_snapshot(),
            determinism=det,
        )
        _write_or_print(_render_report(report, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)
        if det.overall_status == Status.UNKNOWN:
            return 2
        if fail_on_flip and det.overall_status == Status.FAIL:
            return 1
        return 0

    # 4. plan
    if cmd == "plan":
        if not baseline_arg:
            sys.stderr.write("Error: --baseline-cmd is required to seal a pre-registration protocol.\n")
            return 2
        try:
            manifest = create_protocol(
                name=args.name,
                seeds=parse_seeds(seeds_arg),
                metric=metric_arg or "accuracy",
                direction=direction_arg or "higher",
                baseline_cmd=baseline_arg,
                candidate_cmd=candidate_arg or "",
                max_runs=max_runs_arg if max_runs_arg is not None else 20,
                timeout_sec=timeout_arg if timeout_arg is not None else 120,
            )
        except ValueError as err:
            sys.stderr.write(f"Protocol error: {err}\n")
            return 2

        proto_path = Path(protocol_arg or "protocol.seedcheck.json")
        det_audit = scan_script(Path(script_arg)) if script_arg else None
        if not dry_run:
            save_protocol(manifest, proto_path)
            note = f"Sealed protocol written to {proto_path} (sha256: {manifest.protocol_hash})."
        else:
            note = f"[dry-run] Would write sealed protocol to {proto_path} (sha256: {manifest.protocol_hash})."

        report = SeedcheckReport(
            timestamp=now_iso,
            mode="plan_only",
            overall_status=Status.PASS,
            environment=collect_environment_snapshot(),
            protocol=manifest,
            determinism=det_audit,
            notes=[note],
        )
        _write_or_print(_render_report(report, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)
        return 0

    # 5. report
    if cmd == "report":
        tpath = Path(args.target)
        if not tpath.exists():
            sys.stderr.write(f"Error: report target not found: {tpath}\n")
            return 2
        if tpath.is_file():
            raw = json.loads(tpath.read_text(encoding="utf-8"))
            if "tool" in raw and "overall_status" in raw:
                rep = _report_from_dict(raw)
            else:
                trials = load_trials_from_path(tpath)
                manifest = load_protocol(Path(protocol_arg)) if protocol_arg else create_protocol(
                    name="imported-ledger",
                    seeds=sorted({t.seed for t in trials}) or list(DEFAULT_SEEDS),
                    metric=metric_arg or (trials[0].metric_name if trials else "accuracy"),
                    direction=direction_arg or "higher",
                    baseline_cmd="imported",
                    candidate_cmd="imported" if any(t.arm == "candidate" for t in trials) else "",
                )
                comp, overall = analyze_stability(manifest, trials)
                rep = SeedcheckReport(
                    timestamp=now_iso,
                    mode="report_only",
                    overall_status=overall,
                    protocol=manifest,
                    trials=trials,
                    comparison=comp,
                )
        else:
            trials = load_trials_from_path(tpath)
            manifest = load_protocol(Path(protocol_arg)) if protocol_arg else create_protocol(
                name="imported-runs",
                seeds=sorted({t.seed for t in trials}) or list(DEFAULT_SEEDS),
                metric=metric_arg or (trials[0].metric_name if trials else "accuracy"),
                direction=direction_arg or "higher",
                baseline_cmd="imported",
                candidate_cmd="imported" if any(t.arm == "candidate" for t in trials) else "",
            )
            comp, overall = analyze_stability(manifest, trials)
            rep = SeedcheckReport(
                timestamp=now_iso,
                mode="report_only",
                overall_status=overall,
                protocol=manifest,
                trials=trials,
                comparison=comp,
            )
        _write_or_print(_render_report(rep, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)
        return 0

    # 6. compare
    if cmd == "compare":
        trials: list[SeedTrialRecord] = []
        try:
            if args.baseline_dir and args.candidate_dir:
                trials.extend(load_trials_from_path(Path(args.baseline_dir), default_arm="baseline", metric_name=metric_arg or "accuracy"))
                trials.extend(load_trials_from_path(Path(args.candidate_dir), default_arm="candidate", metric_name=metric_arg or "accuracy"))
            elif args.target or runs_dir_arg:
                trials.extend(load_trials_from_path(Path(args.target or runs_dir_arg), metric_name=metric_arg or "accuracy"))
            else:
                sys.stderr.write("Error: provide a runs directory/JSON ledger or --baseline-dir and --candidate-dir.\n")
                return 2
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as err:
            sys.stderr.write(f"Error loading trials: {err}\n")
            return 2

        if protocol_arg:
            manifest = load_protocol(Path(protocol_arg))
            check_protocol_amendments(manifest, observed_trials=trials)
        else:
            inferred_seeds = sorted({t.seed for t in trials}) or list(DEFAULT_SEEDS)
            inferred_metric = metric_arg or (trials[0].metric_name if trials else "accuracy")
            manifest = create_protocol(
                name="ad-hoc-comparison",
                seeds=inferred_seeds,
                metric=inferred_metric,
                direction=direction_arg or "higher",
                baseline_cmd="precomputed",
                candidate_cmd="precomputed" if any(t.arm == "candidate" for t in trials) else "",
                max_runs=max(len(inferred_seeds) * 2, 20),
            )
        comp, overall = analyze_stability(manifest, trials)
        det_audit = scan_script(Path(script_arg)) if script_arg else None
        report = SeedcheckReport(
            timestamp=now_iso,
            mode="compare_only",
            overall_status=overall,
            environment=collect_environment_snapshot(),
            protocol=manifest,
            determinism=det_audit,
            trials=trials,
            comparison=comp,
        )
        _write_or_print(_render_report(report, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)
        if manifest.verification_status == "PROTOCOL_AMENDED":
            return 1
        if fail_on_flip and overall == Status.FAIL:
            return 1
        return 0

    # 7. demo or run
    work_cwd = Path.cwd()
    if cmd == "demo":
        ex_dir = _find_example_dir()
        if ex_dir is None:
            sys.stderr.write("Demo fixture examples/lucky-seed-42/ not found.\n")
            return 2
        work_cwd = ex_dir
        proto_path = ex_dir / "protocol.seedcheck.json"
        manifest = load_protocol(proto_path)
        det_audit = scan_script(ex_dir / "run_experiment.py")
        if dry_run:
            pre_path = ex_dir / "precomputed_runs" / "mirage_ledger.json"
            trials = load_trials_from_path(pre_path)
            mode = "precomputed_dry_run"
        else:
            trials = run_protocol_trials(
                manifest,
                work_cwd=work_cwd,
                runs_dir=Path(runs_dir_arg) if runs_dir_arg else None,
                resume=resume,
                dry_run=False,
            )
            mode = "demo_live"
        comp, overall = analyze_stability(manifest, trials)
        report = SeedcheckReport(
            timestamp=now_iso,
            mode=mode,
            overall_status=overall,
            environment=collect_environment_snapshot(),
            protocol=manifest,
            determinism=det_audit,
            trials=trials,
            comparison=comp,
            notes=["Synthetic deterministic-per-seed fixture: candidate shines on seed=42 and fails overall."],
        )
        _write_or_print(_render_report(report, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)
        if fail_on_flip and overall == Status.FAIL:
            return 1
        return 0

    # cmd == "run"
    if protocol_arg:
        try:
            manifest = load_protocol(Path(protocol_arg))
        except (FileNotFoundError, json.JSONDecodeError, ValueError) as err:
            sys.stderr.write(f"Protocol error: {err}\n")
            return 2
        cli_seeds = parse_seeds(seeds_arg) if seeds_arg is not None else None
        status, reasons = check_protocol_amendments(
            manifest,
            cli_seeds=cli_seeds,
            cli_metric=metric_arg,
            cli_direction=direction_arg,
            cli_baseline_cmd=baseline_arg,
            cli_candidate_cmd=candidate_arg,
        )
        work_cwd = Path(protocol_arg).resolve().parent
        if status == "PROTOCOL_AMENDED":
            comp, overall = analyze_stability(manifest, [])
            report = SeedcheckReport(
                timestamp=now_iso,
                mode="protocol_blocked",
                overall_status=Status.FAIL,
                environment=collect_environment_snapshot(),
                protocol=manifest,
                determinism=scan_script(Path(script_arg)) if script_arg else None,
                trials=[],
                comparison=comp,
                notes=["Execution blocked: sealed SHA-256 protocol_hash mismatch or post-hoc override detected."],
            )
            _write_or_print(_render_report(report, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)
            return 1
    else:
        if not baseline_arg:
            sys.stderr.write("Error: provide --protocol FILE or --baseline-cmd CMD.\n")
            return 2
        try:
            manifest = create_protocol(
                name="inline-seedcheck",
                seeds=parse_seeds(seeds_arg),
                metric=metric_arg or "accuracy",
                direction=direction_arg or "higher",
                baseline_cmd=baseline_arg,
                candidate_cmd=candidate_arg or "",
                max_runs=max_runs_arg if max_runs_arg is not None else 20,
                timeout_sec=timeout_arg if timeout_arg is not None else 120,
            )
        except ValueError as err:
            sys.stderr.write(f"Protocol error: {err}\n")
            return 2

    det_audit = scan_script(Path(script_arg)) if script_arg else None
    try:
        trials = run_protocol_trials(
            manifest,
            work_cwd=work_cwd,
            runs_dir=Path(runs_dir_arg) if runs_dir_arg else None,
            resume=resume,
            dry_run=dry_run,
            max_runs_override=max_runs_arg,
            timeout_override=timeout_arg,
        )
    except ValueError as err:
        sys.stderr.write(f"Budget/Runner error: {err}\n")
        return 2

    comp, overall = analyze_stability(manifest, trials)
    report = SeedcheckReport(
        timestamp=now_iso,
        mode="dry_run" if dry_run else "live_run",
        overall_status=overall,
        environment=collect_environment_snapshot(),
        protocol=manifest,
        determinism=det_audit,
        trials=trials,
        comparison=comp,
    )
    _write_or_print(_render_report(report, fmt, verbose=verbose, quiet=quiet), output_path, dry_run=dry_run)

    if fail_on_flip and overall == Status.FAIL:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
