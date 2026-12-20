"""Pure-Python multi-seed stability analyzer, Seed-42 mirage detector, and reporters."""

from __future__ import annotations

import csv
import html
import io
import json
import math
import statistics
from typing import Any

from .models import (
    ArmSummary,
    ComparisonSummary,
    ProtocolManifest,
    SeedTrialRecord,
    SeedcheckReport,
    Status,
    TrialStatus,
)


def _linear_quantile(sorted_vals: list[float], p: float) -> float:
    """Linearly interpolated quantile (0 <= p <= 1) matching standard Type-7 quantiles."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    idx = p * (n - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_arm(arm: str, planned_seeds: list[int], trials: list[SeedTrialRecord]) -> ArmSummary:
    arm_trials = [t for t in trials if t.arm == arm]
    crash_counts = {st: 0 for st in TrialStatus.CRASH_STATES}
    values_by_seed: dict[int, float] = {}

    for t in arm_trials:
        if t.status == TrialStatus.OK and t.metric_value is not None:
            values_by_seed[t.seed] = float(t.metric_value)
        elif t.status in crash_counts:
            crash_counts[t.status] += 1

    vals = [values_by_seed[s] for s in planned_seeds if s in values_by_seed]
    # Include any extra OK seeds if present so nothing is hidden
    extra_vals = [v for s, v in values_by_seed.items() if s not in set(planned_seeds)]
    all_vals = vals + extra_vals

    ok_count = len(all_vals)
    failed_count = sum(crash_counts.values())

    if ok_count == 0:
        return ArmSummary(
            arm=arm,
            planned_count=len(planned_seeds),
            ok_count=0,
            failed_count=failed_count,
            crash_counts=crash_counts,
            values_by_seed=values_by_seed,
        )

    sv = sorted(all_vals)
    mean_v = statistics.fmean(all_vals)
    sd_v = statistics.stdev(all_vals) if ok_count >= 2 else None
    med_v = statistics.median(all_vals)
    q1 = _linear_quantile(sv, 0.25)
    q3 = _linear_quantile(sv, 0.75)
    return ArmSummary(
        arm=arm,
        planned_count=len(planned_seeds),
        ok_count=ok_count,
        failed_count=failed_count,
        crash_counts=crash_counts,
        mean=round(mean_v, 6),
        sd=round(sd_v, 6) if sd_v is not None else None,
        median=round(med_v, 6),
        iqr=round(q3 - q1, 6),
        q1=round(q1, 6),
        q3=round(q3, 6),
        min_val=round(sv[0], 6),
        max_val=round(sv[-1], 6),
        values_by_seed=values_by_seed,
    )


def _small_n_notice(n_paired: int, n_planned: int) -> str:
    if n_paired == 0:
        return (
            f"Small-n notice: 0 of {n_planned} planned paired seeds succeeded; "
            "no statistical summary can justify an improvement claim."
        )
    if n_paired < 10:
        return (
            f"Small-n notice (n={n_paired} paired seeds): low sample size has weak power for p-values "
            "or asymptotic normal CIs. Seedcheck reports exact per-seed paired deltas, median, IQR, "
            "min-max range, and win/tie/loss counts instead of manufacturing false significance."
        )
    return (
        f"Sample size note (n={n_paired} paired seeds): inspect both mean/median deltas and per-seed "
        "variance (SD/IQR) before generalizing beyond the tested split."
    )


def analyze_stability(
    protocol: ProtocolManifest,
    trials: list[SeedTrialRecord],
) -> tuple[ComparisonSummary, str]:
    """Analyze multi-seed stability, crashes, and Seed-42 rank flips."""
    seeds = list(protocol.seeds)
    has_candidate = bool(protocol.candidate_cmd.strip()) or any(t.arm == "candidate" for t in trials)
    base_summary = summarize_arm("baseline", seeds, trials)
    cand_summary = summarize_arm("candidate", seeds, trials) if has_candidate else None

    all_not_run = bool(trials) and all(t.status == Status.NOT_RUN for t in trials)
    if not trials or all_not_run:
        comp = ComparisonSummary(
            metric=protocol.metric,
            direction=protocol.direction,
            lucky_seed=protocol.lucky_seed,
            baseline=base_summary,
            candidate=cand_summary,
            mirage_status=Status.NOT_RUN,
            mirage_reason="Dry-run or planned protocol only; no trials executed yet.",
            small_n_notice=_small_n_notice(0, len(seeds)),
            verdict=Status.NOT_RUN,
            verdict_label="PLANNED (DRY RUN)",
            verdict_quip="Protocol sealed and ready. Run without --dry-run to expose whether seed=42 is lying.",
        )
        overall = Status.FAIL if protocol.verification_status == "PROTOCOL_AMENDED" else Status.NOT_RUN
        if overall == Status.FAIL:
            comp.verdict = Status.FAIL
            comp.verdict_label = "PROTOCOL AMENDED"
            comp.verdict_quip = "Protocol hash mismatch detected before execution."
        return comp, overall

    # Single-arm baseline audit
    if cand_summary is None:
        n_ok = base_summary.ok_count
        if protocol.verification_status == "PROTOCOL_AMENDED":
            verdict = Status.FAIL
            label = "PROTOCOL AMENDED"
            quip = "Pre-registration seal broken; post-hoc protocol edits invalidates this ledger."
        elif base_summary.failed_count > 0 or n_ok == 0:
            verdict = Status.FAIL
            label = "CRASHED SEEDS"
            quip = f"{base_summary.failed_count} seed(s) crashed or produced non-finite metrics; broken runs stay in the ledger."
        else:
            verdict = Status.PASS
            label = "BASELINE PROFILED"
            quip = f"All {n_ok}/{len(seeds)} baseline seeds completed cleanly."
        comp = ComparisonSummary(
            metric=protocol.metric,
            direction=protocol.direction,
            lucky_seed=protocol.lucky_seed,
            baseline=base_summary,
            candidate=None,
            mirage_status=Status.NOT_RUN,
            mirage_reason="Single-arm run; no candidate arm to check for rank flip.",
            small_n_notice=_small_n_notice(n_ok, len(seeds)),
            verdict=verdict,
            verdict_label=label,
            verdict_quip=quip,
        )
        return comp, verdict

    # Paired two-arm comparison
    paired_seeds = [
        s for s in seeds if s in base_summary.values_by_seed and s in cand_summary.values_by_seed
    ]
    # Also include any extra paired seeds in case of protocol amendment inspection
    for s in sorted(set(base_summary.values_by_seed) & set(cand_summary.values_by_seed)):
        if s not in paired_seeds:
            paired_seeds.append(s)

    paired_deltas: dict[int, float] = {}
    raw_deltas: dict[int, float] = {}
    wins = ties = losses = 0
    sign = 1.0 if protocol.direction == "higher" else -1.0

    for s in paired_seeds:
        b_v = base_summary.values_by_seed[s]
        c_v = cand_summary.values_by_seed[s]
        raw_d = c_v - b_v
        imp_d = sign * raw_d
        raw_deltas[s] = round(raw_d, 6)
        paired_deltas[s] = round(imp_d, 6)
        if imp_d > 1e-12:
            wins += 1
        elif imp_d < -1e-12:
            losses += 1
        else:
            ties += 1

    delta_vals = [paired_deltas[s] for s in paired_seeds]
    mean_delta = round(statistics.fmean(delta_vals), 6) if delta_vals else None
    median_delta = round(statistics.median(delta_vals), 6) if delta_vals else None
    sd_delta = round(statistics.stdev(delta_vals), 6) if len(delta_vals) >= 2 else None

    anchor = protocol.lucky_seed if protocol.lucky_seed in seeds else seeds[0]
    lucky_b = base_summary.values_by_seed.get(anchor)
    lucky_c = cand_summary.values_by_seed.get(anchor)
    lucky_cand_wins: bool | None = None
    if anchor in paired_deltas:
        lucky_cand_wins = paired_deltas[anchor] > 1e-12

    total_crashes = base_summary.failed_count + cand_summary.failed_count
    rank_flip = False
    mirage_status = Status.PASS
    mirage_reason = "No Seed-42 mirage detected."

    if lucky_cand_wins is True:
        flipped_mean = mean_delta is not None and mean_delta <= 0
        flipped_median = median_delta is not None and median_delta <= 0
        if flipped_mean or flipped_median or wins < losses:
            rank_flip = True
            mirage_status = Status.FAIL
            mirage_reason = (
                f"Rank flip detected: candidate wins on lucky seed {anchor} "
                f"({lucky_c:.4f} vs {lucky_b:.4f}, delta {paired_deltas[anchor]:+.4f}), "
                f"but loses across all {len(paired_seeds)} paired seeds "
                f"(mean delta {mean_delta:+.4f}, median delta {median_delta:+.4f}, W/T/L {wins}/{ties}/{losses})."
            )
        elif cand_summary.failed_count > 0:
            mirage_status = Status.WARNING
            mirage_reason = (
                f"Candidate won seed {anchor} on surviving runs, but {cand_summary.failed_count} "
                "candidate seed(s) crashed or produced non-finite metrics."
            )
        elif sd_delta is not None and mean_delta is not None and sd_delta > 1.5 * abs(mean_delta) and wins < len(paired_seeds):
            mirage_status = Status.WARNING
            mirage_reason = (
                f"Candidate wins on average (mean delta {mean_delta:+.4f}), but seed-to-seed "
                f"variance is wide (SD delta {sd_delta:.4f}, W/T/L {wins}/{ties}/{losses})."
            )
        else:
            mirage_reason = (
                f"Anchor seed {anchor} agrees with multi-seed summary "
                f"(mean delta {mean_delta:+.4f}, median delta {median_delta:+.4f}, W/T/L {wins}/{ties}/{losses})."
            )
    elif lucky_cand_wins is False:
        if (mean_delta is not None and mean_delta > 0) and (median_delta is not None and median_delta > 0) and wins > losses:
            mirage_status = Status.WARNING
            mirage_reason = (
                f"Reverse flip: candidate lost on seed {anchor} ({paired_deltas[anchor]:+.4f}) "
                f"yet wins overall (mean delta {mean_delta:+.4f}, W/T/L {wins}/{ties}/{losses})."
            )
        else:
            mirage_status = Status.PASS
            mirage_reason = f"Candidate does not falsely win on anchor seed {anchor}; multi-seed ranking agrees."
    else:
        mirage_status = Status.UNKNOWN
        mirage_reason = f"Anchor seed {anchor} lacks a valid paired comparison."

    # Determine final verdict
    if protocol.verification_status == "PROTOCOL_AMENDED":
        verdict = Status.FAIL
        verdict_label = "PROTOCOL AMENDED"
        verdict_quip = "Nice try moving the goalposts. Locked protocol fields or seed set do not match the SHA-256 seal."
    elif rank_flip:
        verdict = Status.FAIL
        verdict_label = "SEED-42 MIRAGE"
        verdict_quip = f"One lucky seed ({anchor}) fooled the leaderboard; across the full protocol the candidate loses."
    elif cand_summary.ok_count == 0 or base_summary.ok_count == 0:
        verdict = Status.FAIL
        verdict_label = "CRASHED SEEDS"
        verdict_quip = "Zero valid paired seeds survived. You cannot average NaNs and tracebacks into a paper table."
    elif cand_summary.failed_count > 0 or (total_crashes > 0 and protocol.failure_policy == "fail_comparison"):
        verdict = Status.FAIL
        verdict_label = "CRASHED SEEDS"
        verdict_quip = (
            f"{total_crashes} planned seed trial(s) crashed or returned NaN/missing metrics. "
            "Reviewer #2 refuses to average only the seeds that stayed upright."
        )
    elif total_crashes > 0:
        verdict = Status.WARNING
        verdict_label = "PARTIAL CRASHES"
        verdict_quip = f"Baseline had {base_summary.failed_count} crashed seed(s); inspect the crash ledger before trusting deltas."
    elif mean_delta is not None and median_delta is not None and mean_delta > 0 and median_delta > 0 and wins > losses:
        if mirage_status == Status.WARNING:
            verdict = Status.WARNING
            verdict_label = "NOISY GAIN"
            verdict_quip = "Mean and median edge forward, but seed-to-seed spread is wide enough to worry a skeptical reviewer."
        else:
            verdict = Status.PASS
            verdict_label = "VERIFIED GAIN"
            verdict_quip = (
                f"Candidate beats baseline across {wins}/{len(paired_seeds)} pre-registered seeds "
                "with zero crashed runs and no rank flip."
            )
    elif mean_delta is not None and median_delta is not None and mean_delta < 0 and median_delta < 0:
        verdict = Status.FAIL
        verdict_label = "CANDIDATE UNDERPERFORMS"
        verdict_quip = "Candidate trails baseline across pre-registered seeds on both mean and median."
    else:
        verdict = Status.WARNING
        verdict_label = "INCONCLUSIVE"
        verdict_quip = "Mixed seed outcomes with no consistent multi-seed win."

    comp = ComparisonSummary(
        metric=protocol.metric,
        direction=protocol.direction,
        lucky_seed=anchor,
        baseline=base_summary,
        candidate=cand_summary,
        paired_seeds=paired_seeds,
        paired_deltas=paired_deltas,
        raw_paired_deltas=raw_deltas,
        wins=wins,
        ties=ties,
        losses=losses,
        mean_delta=mean_delta,
        median_delta=median_delta,
        sd_delta=sd_delta,
        lucky_seed_baseline=lucky_b,
        lucky_seed_candidate=lucky_c,
        lucky_seed_candidate_wins=lucky_cand_wins,
        rank_flip_detected=rank_flip,
        mirage_status=mirage_status,
        mirage_reason=mirage_reason,
        small_n_notice=_small_n_notice(len(paired_seeds), len(seeds)),
        verdict=verdict,
        verdict_label=verdict_label,
        verdict_quip=verdict_quip,
    )
    return comp, verdict


def _fmt_num(val: float | None, digits: int = 4, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt.format(val)


def render_json(report: SeedcheckReport) -> str:
    return json.dumps(report.to_dict(), indent=2) + "\n"


def render_csv(report: SeedcheckReport) -> str:
    """Export one row per recorded trial, including unsuccessful runs."""
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([
        "arm", "seed", "status", "metric_name", "metric_value",
        "paired_delta", "duration_sec", "returncode",
    ])
    deltas = report.comparison.paired_deltas if report.comparison else {}
    for trial in report.trials:
        delta = None
        if trial.arm == "candidate" and trial.status == TrialStatus.OK:
            delta = deltas.get(trial.seed)
        writer.writerow([
            trial.arm, trial.seed, trial.status, trial.metric_name, trial.metric_value,
            delta, trial.duration_sec, trial.returncode,
        ])
    return out.getvalue()


def render_terminal(report: SeedcheckReport, *, verbose: bool = False, quiet: bool = False) -> str:
    comp = report.comparison
    proto = report.protocol
    if quiet:
        if comp:
            md_str = _fmt_num(comp.mean_delta, signed=True)
            return (
                f"[{report.overall_status}] {comp.verdict_label} | metric={comp.metric} ({comp.direction}) | "
                f"W/T/L={comp.wins}/{comp.ties}/{comp.losses} | mean_delta={md_str} | "
                f"hash={(proto.protocol_hash[:10] if proto else 'none')}\n"
            )
        if report.determinism:
            return f"[{report.overall_status}] AST determinism scan: {report.determinism.script_path} | {report.determinism.summary_note}\n"
        return f"[{report.overall_status}] Seed of Doubt ({report.mode})\n"

    lines: list[str] = []
    lines.append(f"=== {report.tool} ({report.alias} v{report.version}) ===")
    lines.append(f"Overall Status : [{report.overall_status}]" + (f" {comp.verdict_label}" if comp else ""))
    if comp and comp.verdict_quip:
        lines.append(f"Reviewer Note  : {comp.verdict_quip}")
    lines.append(f"Run Mode       : {report.mode}")

    if proto:
        lines.append("")
        lines.append("Pre-Registration Protocol:")
        lines.append(f"  ID / Name    : {proto.protocol_id} ({proto.name})")
        lines.append(f"  Seal Status  : {proto.verification_status} (sha256: {proto.protocol_hash[:16]}...)")
        lines.append(f"  Seeds ({len(proto.seeds)})    : {proto.seeds}")
        lines.append(f"  Metric       : {proto.metric} ({proto.direction} is better) | fixed_split={proto.fixed_split}")
        lines.append(f"  Budget Caps  : max_runs={proto.max_runs}, timeout_sec={proto.timeout_sec}, policy={proto.failure_policy}")
        if proto.amendment_reasons:
            lines.append("  Amendments   :")
            for r in proto.amendment_reasons:
                lines.append(f"    - {r}")

    if comp:
        lines.append("")
        lines.append("Multi-Seed Arm Summary:")
        lines.append(f"  {'Arm':<11} {'OK/Plan':<8} {'Crash':<6} {'Mean +/- SD':<20} {'Median [IQR]':<22} {'Min..Max':<17}")
        for arm_sum in [comp.baseline] + ([comp.candidate] if comp.candidate else []):
            ok_plan = f"{arm_sum.ok_count}/{arm_sum.planned_count}"
            mean_sd = f"{_fmt_num(arm_sum.mean)} +/- {_fmt_num(arm_sum.sd)}"
            med_iqr = f"{_fmt_num(arm_sum.median)} [{_fmt_num(arm_sum.iqr)}]"
            rng = f"{_fmt_num(arm_sum.min_val)}..{_fmt_num(arm_sum.max_val)}"
            lines.append(f"  {arm_sum.arm:<11} {ok_plan:<8} {arm_sum.failed_count:<6} {mean_sd:<20} {med_iqr:<22} {rng:<17}")

        if comp.candidate is not None:
            lines.append("")
            lines.append("Paired Comparison & Seed-42 Mirage Check:")
            lines.append(f"  Paired OK    : {len(comp.paired_seeds)}/{len(proto.seeds) if proto else len(comp.paired_seeds)} | Win/Tie/Loss = {comp.wins}/{comp.ties}/{comp.losses}")
            lines.append(f"  Delta (imp.) : mean {_fmt_num(comp.mean_delta, signed=True)}, median {_fmt_num(comp.median_delta, signed=True)}, SD {_fmt_num(comp.sd_delta)}")
            lines.append(f"  Mirage Gate  : [{comp.mirage_status}] {comp.mirage_reason}")

        total_crashes = comp.baseline.failed_count + (comp.candidate.failed_count if comp.candidate else 0)
        if total_crashes > 0:
            lines.append("")
            lines.append("Crashed / Non-Finite Seed Accounting (Never Dropped):")
            for t in report.trials:
                if t.status != TrialStatus.OK and t.status != Status.NOT_RUN:
                    lines.append(f"  - {t.arm} seed={t.seed}: [{t.status}] rc={t.returncode} {t.error_excerpt}")

        lines.append("")
        lines.append(comp.small_n_notice)

    if report.determinism:
        det = report.determinism
        lines.append("")
        lines.append(f"Determinism AST Scan ({det.script_path}): [{det.overall_status}]")
        lines.append(f"  Summary      : {det.summary_note}")
        lines.append(f"  Frameworks   : {', '.join(det.detected_frameworks) if det.detected_frameworks else 'stdlib only'}")
        for f in det.findings:
            if verbose or f.status in (Status.FAIL, Status.WARNING, Status.UNKNOWN):
                loc = f" (L{f.line})" if f.line else ""
                lines.append(f"  [{f.status:<7}] {f.rule_id} {f.title}{loc}: {f.detail}")
                if verbose and f.recommendation:
                    lines.append(f"            Fix: {f.recommendation}")

    if verbose and report.trials:
        lines.append("")
        lines.append("Per-Seed Trial Ledger:")
        for t in report.trials:
            val_s = _fmt_num(t.metric_value) if t.metric_value is not None else "n/a"
            delta_s = ""
            if comp and t.arm == "candidate" and t.seed in comp.paired_deltas:
                delta_s = f" | delta={_fmt_num(comp.paired_deltas[t.seed], signed=True)}"
            lines.append(f"  {t.arm:<10} seed={t.seed:<5} [{t.status:<14}] {t.metric_name}={val_s}{delta_s} ({t.duration_sec:.3f}s)")

    if verbose and report.environment:
        env = report.environment
        lines.append("")
        lines.append(
            f"Environment: Python {env.get('python_version')} on {env.get('os')} "
            f"(cpus={env.get('cpu_count')}, optional={env.get('optional_packages')})"
        )

    for n in report.notes:
        lines.append(f"Note: {n}")

    return "\n".join(lines) + "\n"


def render_markdown(report: SeedcheckReport) -> str:
    lines: list[str] = []
    comp = report.comparison
    proto = report.protocol
    lines.append(f"# {report.tool} (`{report.alias}`) Report")
    lines.append("")
    lines.append(f"- **Overall Status**: `{report.overall_status}`" + (f" ({comp.verdict_label})" if comp else ""))
    lines.append(f"- **Mode**: `{report.mode}`")
    if proto:
        lines.append(f"- **Protocol**: `{proto.protocol_id}` (`{proto.verification_status}`, SHA-256 `{proto.protocol_hash[:16]}...`)")
        lines.append(f"- **Pre-Registered Seeds**: `{proto.seeds}`")
        lines.append(f"- **Metric**: `{proto.metric}` (`{proto.direction}` is better)")
    if comp and comp.verdict_quip:
        lines.append(f"- **Reviewer Verdict**: {comp.verdict_quip}")
    lines.append("")

    if comp:
        lines.append("## Arm Summary")
        lines.append("")
        lines.append("| Arm | OK / Planned | Crashed | Mean +/- SD | Median [IQR] | Min..Max |")
        lines.append("| --- | :---: | ---: | ---: | ---: | ---: |")
        for a in [comp.baseline] + ([comp.candidate] if comp.candidate else []):
            lines.append(
                f"| `{a.arm}` | {a.ok_count}/{a.planned_count} | {a.failed_count} | "
                f"{_fmt_num(a.mean)} +/- {_fmt_num(a.sd)} | {_fmt_num(a.median)} [{_fmt_num(a.iqr)}] | "
                f"{_fmt_num(a.min_val)}..{_fmt_num(a.max_val)} |"
            )
        lines.append("")

        if comp.candidate is not None:
            lines.append("## Paired Seed-by-Seed Ledger")
            lines.append("")
            lines.append(f"**Mirage Gate**: `{comp.mirage_status}` — {comp.mirage_reason}")
            lines.append("")
            lines.append("| Seed | Baseline | Candidate | Improvement Delta | Outcome |")
            lines.append("| ---: | ---: | ---: | ---: | --- |")
            b_map = {t.seed: t for t in report.trials if t.arm == "baseline"}
            c_map = {t.seed: t for t in report.trials if t.arm == "candidate"}
            ordered_seeds = list(proto.seeds) if proto else sorted(set(b_map) | set(c_map))
            for s in ordered_seeds:
                bt = b_map.get(s)
                ct = c_map.get(s)
                b_str = _fmt_num(bt.metric_value) if bt and bt.status == TrialStatus.OK else (bt.status if bt else "MISSING")
                c_str = _fmt_num(ct.metric_value) if ct and ct.status == TrialStatus.OK else (ct.status if ct else "MISSING")
                d_val = comp.paired_deltas.get(s)
                d_str = _fmt_num(d_val, signed=True) if d_val is not None else "n/a"
                tag = "Anchor" if s == comp.lucky_seed else ""
                if d_val is not None:
                    out_s = ("Win" if d_val > 1e-12 else ("Loss" if d_val < -1e-12 else "Tie")) + (f" ({tag})" if tag else "")
                else:
                    out_s = "Crashed / Unpaired"
                lines.append(f"| `{s}` | {b_str} | {c_str} | {d_str} | {out_s} |")
            lines.append("")
            lines.append(f"> {comp.small_n_notice}")
            lines.append("")

    if report.determinism:
        det = report.determinism
        lines.append(f"## Determinism AST Audit (`{det.script_path}`)")
        lines.append("")
        lines.append("| Rule | Status | Check | Detail |")
        lines.append("| --- | :---: | --- | --- |")
        for f in det.findings:
            lines.append(f"| `{f.rule_id}` | `{f.status}` | {f.title} | {f.detail} |")
        lines.append("")

    return "\n".join(lines)


def render_latex(report: SeedcheckReport) -> str:
    """Emit a camera-ready LaTeX tabular snippet with Mean+-SD, Median[IQR], W/T/L, and crashes."""
    comp = report.comparison
    proto = report.protocol
    if comp is None:
        return "% No multi-seed comparison available for LaTeX export.\n"

    metric_tex = comp.metric.replace("_", "\\_")
    n_seeds = len(proto.seeds) if proto else comp.baseline.planned_count
    lines = [
        "% Camera-ready multi-seed ledger generated by Seed of Doubt (seedcheck)",
        "% Requires \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Multi-seed evaluation on \\texttt{{{metric_tex}}} across {n_seeds} pre-registered seeds "
        f"({comp.baseline.planned_count} planned; verdict: {comp.verdict_label}).}}",
        f"\\label{{tab:seedcheck-{comp.metric.lower().replace('_', '-')}}}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Arm & OK / Plan & Crashed & Mean $\\pm$ SD & Median [IQR] & Min--Max & W/T/L \\\\",
        "\\midrule",
    ]
    arms = [comp.baseline] + ([comp.candidate] if comp.candidate else [])
    for a in arms:
        wtl = "--" if a.arm == "baseline" or comp.candidate is None else f"{comp.wins}/{comp.ties}/{comp.losses}"
        lines.append(
            f"{a.arm.capitalize()} & {a.ok_count}/{a.planned_count} & {a.failed_count} & "
            f"${_fmt_num(a.mean)} \\pm {_fmt_num(a.sd)}$ & "
            f"${_fmt_num(a.median)}$ [${_fmt_num(a.iqr)}$] & "
            f"${_fmt_num(a.min_val)}$--${_fmt_num(a.max_val)}$ & {wtl} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"% Protocol SHA-256: {proto.protocol_hash if proto else 'n/a'}",
            f"% {comp.small_n_notice}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _build_paired_svg(comp: ComparisonSummary, proto: ProtocolManifest | None) -> str:
    """Build an inline SVG paired dot-plot + spread summary for the HTML Seed Ledger."""
    w, h = 760, 290
    pad_l, pad_r, pad_t, pad_b = 76, 42, 34, 46
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    all_vals: list[float] = list(comp.baseline.values_by_seed.values())
    if comp.candidate:
        all_vals.extend(comp.candidate.values_by_seed.values())
    if not all_vals:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">'
            '<rect width="100%" height="100%" rx="10" fill="#0F172A"/>'
            f'<text x="{w//2}" y="{h//2}" fill="#94A3B8" font-family="monospace" font-size="14" text-anchor="middle">'
            'No numeric trial values recorded yet (dry-run or all crashed).</text></svg>'
        )

    vmin = min(all_vals)
    vmax = max(all_vals)
    span = vmax - vmin
    if span < 1e-6:
        span = 0.05
    ymin = vmin - span * 0.16
    ymax = vmax + span * 0.16

    def y_of(val: float) -> float:
        frac = (val - ymin) / (ymax - ymin)
        return pad_t + plot_h * (1.0 - frac)

    x_base = pad_l + plot_w * 0.28
    x_cand = pad_l + plot_w * 0.72
    if comp.candidate is None:
        x_base = pad_l + plot_w * 0.50

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" xmlns="http://www.w3.org/2000/svg">',
        f'<rect width="{w}" height="{h}" rx="12" fill="#0B1220" stroke="#1E293B"/>',
    ]

    # Grid lines & Y ticks
    for i in range(5):
        frac = i / 4.0
        yv = ymin + (ymax - ymin) * frac
        yp = y_of(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#1E293B" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" fill="#94A3B8" font-family="monospace" font-size="11" text-anchor="end">{yv:.3f}</text>')

    # IQR & median boxes
    def draw_spread(arm_sum: ArmSummary, cx: float, fill_col: str, stroke_col: str) -> None:
        if arm_sum.q1 is not None and arm_sum.q3 is not None:
            y_q3 = y_of(arm_sum.q3)
            y_q1 = y_of(arm_sum.q1)
            box_h = max(3.0, y_q1 - y_q3)
            parts.append(f'<rect x="{cx - 26:.1f}" y="{y_q3:.1f}" width="52" height="{box_h:.1f}" rx="4" fill="{fill_col}" fill-opacity="0.22" stroke="{stroke_col}" stroke-width="1.5"/>')
        if arm_sum.median is not None:
            ym = y_of(arm_sum.median)
            parts.append(f'<line x1="{cx - 30:.1f}" y1="{ym:.1f}" x2="{cx + 30:.1f}" y2="{ym:.1f}" stroke="#F8FAFC" stroke-width="2.5"/>')

    draw_spread(comp.baseline, x_base, "#38BDF8", "#38BDF8")
    if comp.candidate is not None:
        draw_spread(comp.candidate, x_cand, "#A78BFA", "#A78BFA")

    # Paired slope lines
    seeds = list(proto.seeds) if proto else sorted(set(comp.baseline.values_by_seed) | (set(comp.candidate.values_by_seed) if comp.candidate else set()))
    if comp.candidate is not None:
        for idx, s in enumerate(seeds):
            bv = comp.baseline.values_by_seed.get(s)
            cv = comp.candidate.values_by_seed.get(s)
            if bv is not None and cv is not None:
                delta = comp.paired_deltas.get(s, 0.0)
                is_lucky = s == comp.lucky_seed
                col = "#F59E0B" if is_lucky else ("#22C55E" if delta > 1e-12 else ("#EF4444" if delta < -1e-12 else "#94A3B8"))
                sw = "2.8" if is_lucky else "1.8"
                dash = "" if is_lucky else ' stroke-opacity="0.75"'
                parts.append(f'<line x1="{x_base:.1f}" y1="{y_of(bv):.1f}" x2="{x_cand:.1f}" y2="{y_of(cv):.1f}" stroke="{col}" stroke-width="{sw}"{dash}/>')

    # Seed dots
    for idx, s in enumerate(seeds):
        jitter = ((idx % 3) - 1) * 4.5
        is_lucky = s == comp.lucky_seed
        bv = comp.baseline.values_by_seed.get(s)
        if bv is not None:
            r = 6.5 if is_lucky else 5.0
            stroke = "#F59E0B" if is_lucky else "#0F172A"
            parts.append(f'<circle cx="{x_base + jitter:.1f}" cy="{y_of(bv):.1f}" r="{r}" fill="#38BDF8" stroke="{stroke}" stroke-width="2"/>')
            if is_lucky:
                parts.append(f'<text x="{x_base - 36:.1f}" y="{y_of(bv) + 4:.1f}" fill="#FBBF24" font-family="monospace" font-size="11" text-anchor="end">seed={s}</text>')
        if comp.candidate is not None:
            cv = comp.candidate.values_by_seed.get(s)
            if cv is not None:
                r = 6.5 if is_lucky else 5.0
                stroke = "#F59E0B" if is_lucky else "#0F172A"
                fill = "#FBBF24" if is_lucky else "#A78BFA"
                parts.append(f'<circle cx="{x_cand + jitter:.1f}" cy="{y_of(cv):.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')
                if is_lucky:
                    parts.append(f'<text x="{x_cand + 36:.1f}" y="{y_of(cv) + 4:.1f}" fill="#FBBF24" font-family="monospace" font-size="11" text-anchor="start">seed={s}</text>')

    parts.append(f'<text x="{x_base:.1f}" y="{h - 14}" fill="#E2E8F0" font-family="sans-serif" font-size="13" font-weight="bold" text-anchor="middle">Baseline</text>')
    if comp.candidate is not None:
        parts.append(f'<text x="{x_cand:.1f}" y="{h - 14}" fill="#E2E8F0" font-family="sans-serif" font-size="13" font-weight="bold" text-anchor="middle">Candidate</text>')
    parts.append(f'<text x="{pad_l}" y="20" fill="#CBD5E1" font-family="sans-serif" font-size="12">Paired Seed Trajectory ({html.escape(comp.metric)}, {comp.direction} is better; amber = anchor seed {comp.lucky_seed})</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def render_html_ledger(report: SeedcheckReport) -> str:
    """Render an offline dark-mode HTML Predeclared Seed Ledger with inline SVG spread plot."""
    comp = report.comparison
    proto = report.protocol

    badge_colors = {
        Status.PASS: ("#14532D", "#86EFAC"),
        Status.FAIL: ("#7F1D1D", "#FCA5A5"),
        Status.WARNING: ("#78350F", "#FDE68A"),
        Status.NOT_RUN: ("#1E293B", "#CBD5E1"),
        Status.UNKNOWN: ("#312E81", "#C7D2FE"),
    }
    bg_b, fg_b = badge_colors.get(report.overall_status, ("#1E293B", "#E2E8F0"))

    svg_plot = _build_paired_svg(comp, proto) if comp else ""

    rows_html: list[str] = []
    if comp:
        b_map = {t.seed: t for t in report.trials if t.arm == "baseline"}
        c_map = {t.seed: t for t in report.trials if t.arm == "candidate"}
        ordered_seeds = list(proto.seeds) if proto else sorted(set(b_map) | set(c_map))
        for s in ordered_seeds:
            bt = b_map.get(s)
            ct = c_map.get(s)
            b_st = bt.status if bt else "MISSING"
            c_st = ct.status if ct else ("N/A" if comp.candidate is None else "MISSING")
            b_val = _fmt_num(bt.metric_value) if bt and bt.status == TrialStatus.OK else b_st
            c_val = _fmt_num(ct.metric_value) if ct and ct.status == TrialStatus.OK else c_st
            d_val = comp.paired_deltas.get(s)
            d_str = _fmt_num(d_val, signed=True) if d_val is not None else "n/a"
            has_crash = (bt and bt.status not in (TrialStatus.OK, Status.NOT_RUN)) or (ct and ct.status not in (TrialStatus.OK, Status.NOT_RUN))
            if has_crash:
                row_kind = "crash"
                badge = '<span class="pill fail">CRASH / NON-FINITE</span>'
            elif d_val is not None and d_val > 1e-12:
                row_kind = "win"
                badge = '<span class="pill pass">WIN</span>'
            elif d_val is not None and d_val < -1e-12:
                row_kind = "loss"
                badge = '<span class="pill fail">LOSS</span>'
            else:
                row_kind = "ok"
                badge = '<span class="pill warn">TIE / PLANNED</span>'
            anchor_tag = ' <span class="pill amber">ANCHOR</span>' if s == comp.lucky_seed else ""
            err_note = " ".join(x.error_excerpt for x in (bt, ct) if x and x.error_excerpt).strip()
            rows_html.append(
                f'<tr data-kind="{row_kind}">'
                f"<td><code>{s}</code>{anchor_tag}</td>"
                f"<td>{html.escape(b_val)} <small>({html.escape(b_st)})</small></td>"
                f"<td>{html.escape(c_val)} <small>({html.escape(c_st)})</small></td>"
                f"<td><code>{html.escape(d_str)}</code></td>"
                f"<td>{badge}</td>"
                f"<td><small>{html.escape(err_note[:140])}</small></td>"
                f"</tr>"
            )

    det_rows: list[str] = []
    if report.determinism:
        for f in report.determinism.findings:
            det_rows.append(
                f"<tr><td><code>{html.escape(f.rule_id)}</code></td>"
                f"<td><span class='pill {f.status.lower()}'>{html.escape(f.status)}</span></td>"
                f"<td>{html.escape(f.title)}</td>"
                f"<td>{html.escape(f.detail)}</td></tr>"
            )

    proto_html = ""
    if proto:
        proto_html = f"""
        <div class="card">
          <div class="k">Protocol Seal ({html.escape(proto.verification_status)})</div>
          <div class="v"><code>{html.escape(proto.protocol_hash[:20])}...</code></div>
          <div class="sub">Seeds: {html.escape(str(proto.seeds))} | Metric: {html.escape(proto.metric)} ({html.escape(proto.direction)})</div>
        </div>
        """

    stats_cards = ""
    if comp:
        crashes = comp.baseline.failed_count + (comp.candidate.failed_count if comp.candidate else 0)
        stats_cards = f"""
        <div class="grid">
          {proto_html}
          <div class="card">
            <div class="k">Baseline ({comp.baseline.ok_count}/{comp.baseline.planned_count} OK)</div>
            <div class="v">{_fmt_num(comp.baseline.mean)} &plusmn; {_fmt_num(comp.baseline.sd)}</div>
            <div class="sub">Median {_fmt_num(comp.baseline.median)} | IQR {_fmt_num(comp.baseline.iqr)}</div>
          </div>
          <div class="card">
            <div class="k">Candidate ({comp.candidate.ok_count if comp.candidate else 0}/{comp.candidate.planned_count if comp.candidate else 0} OK)</div>
            <div class="v">{_fmt_num(comp.candidate.mean) if comp.candidate else 'n/a'} &plusmn; {_fmt_num(comp.candidate.sd) if comp.candidate else 'n/a'}</div>
            <div class="sub">Median {_fmt_num(comp.candidate.median) if comp.candidate else 'n/a'} | W/T/L {comp.wins}/{comp.ties}/{comp.losses}</div>
          </div>
          <div class="card">
            <div class="k">Crashed / Non-Finite Seeds</div>
            <div class="v">{crashes}</div>
            <div class="sub">{html.escape(comp.mirage_reason)}</div>
          </div>
        </div>
        """

    title_lbl = comp.verdict_label if comp else report.overall_status
    quip = comp.verdict_quip if comp else (report.determinism.summary_note if report.determinism else "")
    small_n = f"<p class='notice'>{html.escape(comp.small_n_notice)}</p>" if comp else ""
    ledger_panel = ""
    if rows_html:
        ledger_panel = (
            "<div class='panel'><div class='filters'>"
            "<button class='active' onclick=\"filterRows('all', this)\">All Seeds</button>"
            "<button onclick=\"filterRows('win', this)\">Wins</button>"
            "<button onclick=\"filterRows('loss', this)\">Losses</button>"
            "<button onclick=\"filterRows('crash', this)\">Crashes</button>"
            "</div><table id='ledger'><thead><tr><th>Seed</th><th>Baseline</th><th>Candidate</th>"
            "<th>Delta (imp.)</th><th>Outcome</th><th>Notes</th></tr></thead><tbody>"
            + "".join(rows_html)
            + "</tbody></table></div>"
        )
    det_panel = ""
    if det_rows:
        det_panel = (
            "<div class='panel'><h3>Determinism AST Audit</h3><table><thead>"
            "<tr><th>Rule</th><th>Status</th><th>Check</th><th>Detail</th></tr></thead><tbody>"
            + "".join(det_rows)
            + "</tbody></table></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Seed of Doubt — Predeclared Seed Ledger</title>
<style>
  body {{ margin: 0; padding: 24px; background: #090E1A; color: #E2E8F0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  .head {{ display: flex; justify-content: space-between; align-items: center; gap: 16px; border-bottom: 1px solid #1E293B; padding-bottom: 16px; margin-bottom: 18px; }}
  h1 {{ margin: 0; font-size: 22px; color: #F8FAFC; }}
  .quip {{ margin: 6px 0 0; color: #94A3B8; font-size: 14px; }}
  .verdict {{ padding: 8px 14px; border-radius: 8px; font-weight: 700; font-size: 14px; background: {bg_b}; color: {fg_b}; white-space: nowrap; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .card {{ background: #111827; border: 1px solid #1F2937; border-radius: 10px; padding: 12px 14px; }}
  .k {{ font-size: 12px; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.04em; }}
  .v {{ font-size: 20px; font-weight: 700; color: #F8FAFC; margin: 4px 0; }}
  .sub {{ font-size: 12px; color: #CBD5E1; }}
  .panel {{ background: #111827; border: 1px solid #1F2937; border-radius: 10px; padding: 14px; margin-bottom: 18px; }}
  .filters {{ display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }}
  button {{ background: #1E293B; color: #E2E8F0; border: 1px solid #334155; border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 12px; }}
  button.active {{ background: #2563EB; border-color: #3B82F6; color: #FFFFFF; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #1F2937; }}
  th {{ color: #94A3B8; font-size: 12px; text-transform: uppercase; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .pill.pass {{ background: #14532D; color: #86EFAC; }}
  .pill.fail {{ background: #7F1D1D; color: #FCA5A5; }}
  .pill.warn, .pill.warning {{ background: #78350F; color: #FDE68A; }}
  .pill.not_run, .pill.unknown {{ background: #1E293B; color: #CBD5E1; }}
  .pill.amber {{ background: #78350F; color: #FBBF24; margin-left: 4px; }}
  .notice {{ background: #0F172A; border-left: 3px solid #F59E0B; padding: 10px 14px; font-size: 13px; color: #CBD5E1; border-radius: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <div>
      <h1>Seed of Doubt &mdash; Predeclared Seed Ledger</h1>
      <p class="quip">{html.escape(quip)}</p>
    </div>
    <div class="verdict">{html.escape(report.overall_status)} &middot; {html.escape(title_lbl)}</div>
  </div>
  {stats_cards}
  <div class="panel">{svg_plot}</div>
  {small_n}
  {ledger_panel}
  {det_panel}
</div>
<script>
function filterRows(kind, btn) {{
  document.querySelectorAll('.filters button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#ledger tbody tr').forEach(tr => {{
    tr.style.display = (kind === 'all' || tr.dataset.kind === kind) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
