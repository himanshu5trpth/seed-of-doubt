"""Pre-registration protocol manifest sealer and SHA-256 tamper detector."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .models import DEFAULT_SEEDS, ProtocolManifest, SeedTrialRecord


def compute_protocol_hash(manifest: ProtocolManifest) -> str:
    """Compute canonical SHA-256 digest over locked pre-registration protocol fields."""
    canonical = json.dumps(
        manifest.canonical_payload(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def parse_seeds(raw: str | Iterable[int] | None) -> list[int]:
    if raw is None:
        return list(DEFAULT_SEEDS)
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
        seeds = [int(p) for p in parts]
    else:
        seeds = [int(x) for x in raw]
    if not seeds:
        raise ValueError("Seed list cannot be empty.")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds are not allowed in a pre-registered protocol: {seeds}")
    return seeds


def create_protocol(
    *,
    name: str,
    seeds: list[int] | None = None,
    metric: str = "accuracy",
    direction: str = "higher",
    baseline_cmd: str = "",
    candidate_cmd: str = "",
    fixed_split: bool = True,
    max_runs: int = 20,
    timeout_sec: int = 120,
    failure_policy: str = "record_and_continue",
    lucky_seed: int | None = None,
    notes: str = "",
    protocol_id: str | None = None,
) -> ProtocolManifest:
    """Build and SHA-256 seal a pre-registration protocol manifest."""
    clean_seeds = parse_seeds(seeds)
    if direction not in ("higher", "lower"):
        raise ValueError(f"Invalid direction '{direction}': expected 'higher' or 'lower'.")
    if not metric.strip():
        raise ValueError("Metric name cannot be empty.")
    if timeout_sec <= 0:
        raise ValueError("timeout_sec must be positive.")
    arms = 2 if candidate_cmd.strip() else 1
    planned = len(clean_seeds) * arms
    if max_runs < planned:
        raise ValueError(
            f"Budget cap exceeded: {planned} planned runs ({len(clean_seeds)} seeds x {arms} arm(s)) > max_runs={max_runs}."
        )
    if failure_policy not in ("record_and_continue", "abort_on_crash", "fail_comparison"):
        raise ValueError(f"Invalid failure_policy: {failure_policy}")

    anchor = int(lucky_seed) if lucky_seed is not None else (42 if 42 in clean_seeds else clean_seeds[0])
    manifest = ProtocolManifest(
        protocol_id=protocol_id or f"proto-{uuid.uuid4().hex[:10]}",
        name=name,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        seeds=clean_seeds,
        metric=metric.strip(),
        direction=direction,
        baseline_cmd=baseline_cmd.strip(),
        candidate_cmd=candidate_cmd.strip(),
        fixed_split=bool(fixed_split),
        max_runs=int(max_runs),
        timeout_sec=int(timeout_sec),
        failure_policy=failure_policy,
        lucky_seed=anchor,
        notes=notes,
        verification_status="SEALED",
    )
    manifest.protocol_hash = compute_protocol_hash(manifest)
    return manifest


def verify_protocol(manifest: ProtocolManifest) -> ProtocolManifest:
    """Verify the stored SHA-256 protocol_hash against canonical protocol fields."""
    expected = compute_protocol_hash(manifest)
    reasons = list(manifest.amendment_reasons)
    if not manifest.protocol_hash:
        manifest.verification_status = "UNSEALED"
        if "Protocol has no SHA-256 protocol_hash." not in reasons:
            reasons.append("Protocol has no SHA-256 protocol_hash.")
    elif manifest.protocol_hash != expected:
        manifest.verification_status = "PROTOCOL_AMENDED"
        msg = (
            f"SHA-256 mismatch: sealed={manifest.protocol_hash[:12]}... "
            f"!= computed={expected[:12]}... (protocol fields altered after sealing)."
        )
        if msg not in reasons:
            reasons.append(msg)
    else:
        manifest.verification_status = "SEALED"
    manifest.amendment_reasons = reasons
    return manifest


def save_protocol(manifest: ProtocolManifest, path: Path) -> Path:
    manifest.protocol_hash = compute_protocol_hash(manifest)
    manifest.verification_status = "SEALED"
    manifest.amendment_reasons = []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8")
    return path


def load_protocol(path: Path) -> ProtocolManifest:
    if not path.is_file():
        raise FileNotFoundError(f"Protocol manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    manifest = ProtocolManifest.from_dict(data)
    return verify_protocol(manifest)


def check_protocol_amendments(
    manifest: ProtocolManifest,
    *,
    cli_seeds: list[int] | None = None,
    cli_metric: str | None = None,
    cli_direction: str | None = None,
    cli_baseline_cmd: str | None = None,
    cli_candidate_cmd: str | None = None,
    observed_trials: list[SeedTrialRecord] | None = None,
) -> tuple[str, list[str]]:
    """Detect post-hoc overrides or seed/metric cherry-picking against a sealed protocol."""
    verify_protocol(manifest)
    reasons = list(manifest.amendment_reasons)

    if cli_seeds is not None and list(cli_seeds) != list(manifest.seeds):
        reasons.append(f"CLI --seeds {cli_seeds} differs from locked protocol seeds {manifest.seeds}.")
    if cli_metric is not None and cli_metric != manifest.metric:
        reasons.append(f"CLI --metric '{cli_metric}' differs from locked metric '{manifest.metric}'.")
    if cli_direction is not None and cli_direction != manifest.direction:
        reasons.append(f"CLI --direction '{cli_direction}' differs from locked direction '{manifest.direction}'.")
    if cli_baseline_cmd is not None and cli_baseline_cmd.strip() != manifest.baseline_cmd:
        reasons.append("CLI --baseline-cmd differs from locked baseline_cmd.")
    if cli_candidate_cmd is not None and cli_candidate_cmd.strip() != manifest.candidate_cmd:
        reasons.append("CLI --candidate-cmd differs from locked candidate_cmd.")

    if observed_trials is not None:
        expected_seeds = set(manifest.seeds)
        arms = ["baseline"] + (["candidate"] if manifest.candidate_cmd else [])
        for arm in arms:
            arm_seeds = {t.seed for t in observed_trials if t.arm == arm}
            missing = sorted(expected_seeds - arm_seeds)
            extra = sorted(arm_seeds - expected_seeds)
            if missing:
                reasons.append(f"Arm '{arm}' is missing pre-registered seed(s): {missing} (possible cherry-picking).")
            if extra:
                reasons.append(f"Arm '{arm}' contains unscheduled seed(s): {extra} (post-hoc addition).")
            wrong_metric = sorted({t.metric_name for t in observed_trials if t.arm == arm and t.metric_name != manifest.metric})
            if wrong_metric:
                reasons.append(f"Arm '{arm}' switched metric to {wrong_metric} instead of '{manifest.metric}'.")

    if reasons:
        manifest.verification_status = "PROTOCOL_AMENDED"
        manifest.amendment_reasons = reasons
    return manifest.verification_status, reasons
