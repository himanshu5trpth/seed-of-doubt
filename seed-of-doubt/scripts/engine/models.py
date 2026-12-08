"""Data models and 5-state / trial-outcome taxonomies for Seed of Doubt (`seedcheck`)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

PROJECT_NAME = "Seed of Doubt"
SLUG = "seed-of-doubt"
ALIAS = "seedcheck"
VERSION = "0.1.0"
DEFAULT_SEEDS = [42, 101, 202, 303, 404]


class Status:
    """Five-state verification taxonomy used across all Seed of Doubt checks."""

    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    NOT_RUN = "NOT_RUN"
    UNKNOWN = "UNKNOWN"

    ALL = (PASS, FAIL, WARNING, NOT_RUN, UNKNOWN)


class TrialStatus:
    """Explicit per-seed execution outcome taxonomy (crashed seeds are never dropped)."""

    OK = "OK"
    FAILED_NONZERO = "FAILED_NONZERO"
    TIMEOUT = "TIMEOUT"
    NAN_METRIC = "NAN_METRIC"
    MISSING_METRIC = "MISSING_METRIC"

    CRASH_STATES = (FAILED_NONZERO, TIMEOUT, NAN_METRIC, MISSING_METRIC)
    ALL = (OK, FAILED_NONZERO, TIMEOUT, NAN_METRIC, MISSING_METRIC)


@dataclass
class DeterminismFinding:
    rule_id: str
    status: str
    title: str
    line: int | None = None
    snippet: str = ""
    detail: str = ""
    recommendation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeterminismAudit:
    script_path: str
    overall_status: str
    detected_seed_args: list[str] = field(default_factory=list)
    detected_seed_calls: list[str] = field(default_factory=list)
    detected_frameworks: list[str] = field(default_factory=list)
    metric_emissions: list[str] = field(default_factory=list)
    findings: list[DeterminismFinding] = field(default_factory=list)
    summary_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "script_path": self.script_path,
            "overall_status": self.overall_status,
            "detected_seed_args": list(self.detected_seed_args),
            "detected_seed_calls": list(self.detected_seed_calls),
            "detected_frameworks": list(self.detected_frameworks),
            "metric_emissions": list(self.metric_emissions),
            "findings": [f.to_dict() for f in self.findings],
            "summary_note": self.summary_note,
        }


@dataclass
class ProtocolManifest:
    protocol_id: str
    name: str
    created_at: str
    seeds: list[int]
    metric: str
    direction: str
    baseline_cmd: str
    candidate_cmd: str = ""
    fixed_split: bool = True
    max_runs: int = 20
    timeout_sec: int = 120
    failure_policy: str = "record_and_continue"
    lucky_seed: int = 42
    notes: str = ""
    schema_version: str = "1.0"
    protocol_hash: str = ""
    verification_status: str = "SEALED"
    amendment_reasons: list[str] = field(default_factory=list)

    def canonical_payload(self) -> dict[str, Any]:
        """Fields locked under the tamper-evident SHA-256 protocol_hash."""
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "name": self.name,
            "seeds": [int(s) for s in self.seeds],
            "metric": self.metric,
            "direction": self.direction,
            "baseline_cmd": self.baseline_cmd,
            "candidate_cmd": self.candidate_cmd,
            "fixed_split": bool(self.fixed_split),
            "max_runs": int(self.max_runs),
            "timeout_sec": int(self.timeout_sec),
            "failure_policy": self.failure_policy,
            "lucky_seed": int(self.lucky_seed),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProtocolManifest":
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            protocol_id=str(data.get("protocol_id", "")),
            name=str(data.get("name", "seedcheck-protocol")),
            created_at=str(data.get("created_at", "")),
            seeds=[int(x) for x in data.get("seeds", [])],
            metric=str(data.get("metric", "accuracy")),
            direction=str(data.get("direction", "higher")),
            baseline_cmd=str(data.get("baseline_cmd", "")),
            candidate_cmd=str(data.get("candidate_cmd", "")),
            fixed_split=bool(data.get("fixed_split", True)),
            max_runs=int(data.get("max_runs", 20)),
            timeout_sec=int(data.get("timeout_sec", 120)),
            failure_policy=str(data.get("failure_policy", "record_and_continue")),
            lucky_seed=int(data.get("lucky_seed", 42)),
            notes=str(data.get("notes", "")),
            protocol_hash=str(data.get("protocol_hash", "")),
            verification_status=str(data.get("verification_status", "UNSEALED")),
            amendment_reasons=list(data.get("amendment_reasons", [])),
        )


@dataclass
class SeedTrialRecord:
    arm: str
    seed: int
    status: str
    metric_name: str
    metric_value: float | None = None
    returncode: int | None = None
    duration_sec: float = 0.0
    command: str = ""
    output_dir: str = ""
    error_excerpt: str = ""
    stdout_excerpt: str = ""
    started_at: str = ""
    finished_at: str = ""
    precomputed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SeedTrialRecord":
        raw_val = data.get("metric_value")
        val = float(raw_val) if raw_val is not None else None
        return cls(
            arm=str(data["arm"]),
            seed=int(data["seed"]),
            status=str(data["status"]),
            metric_name=str(data.get("metric_name", "accuracy")),
            metric_value=val,
            returncode=data.get("returncode"),
            duration_sec=float(data.get("duration_sec", 0.0)),
            command=str(data.get("command", "")),
            output_dir=str(data.get("output_dir", "")),
            error_excerpt=str(data.get("error_excerpt", "")),
            stdout_excerpt=str(data.get("stdout_excerpt", "")),
            started_at=str(data.get("started_at", "")),
            finished_at=str(data.get("finished_at", "")),
            precomputed=bool(data.get("precomputed", False)),
        )


@dataclass
class ArmSummary:
    arm: str
    planned_count: int
    ok_count: int
    failed_count: int
    crash_counts: dict[str, int] = field(default_factory=dict)
    mean: float | None = None
    sd: float | None = None
    median: float | None = None
    iqr: float | None = None
    q1: float | None = None
    q3: float | None = None
    min_val: float | None = None
    max_val: float | None = None
    values_by_seed: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["values_by_seed"] = {str(k): v for k, v in self.values_by_seed.items()}
        return d


@dataclass
class ComparisonSummary:
    metric: str
    direction: str
    lucky_seed: int
    baseline: ArmSummary
    candidate: ArmSummary | None
    paired_seeds: list[int] = field(default_factory=list)
    paired_deltas: dict[int, float] = field(default_factory=dict)
    raw_paired_deltas: dict[int, float] = field(default_factory=dict)
    wins: int = 0
    ties: int = 0
    losses: int = 0
    mean_delta: float | None = None
    median_delta: float | None = None
    sd_delta: float | None = None
    lucky_seed_baseline: float | None = None
    lucky_seed_candidate: float | None = None
    lucky_seed_candidate_wins: bool | None = None
    rank_flip_detected: bool = False
    mirage_status: str = Status.NOT_RUN
    mirage_reason: str = ""
    small_n_notice: str = ""
    verdict: str = Status.NOT_RUN
    verdict_label: str = "NOT_RUN"
    verdict_quip: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["paired_deltas"] = {str(k): v for k, v in self.paired_deltas.items()}
        d["raw_paired_deltas"] = {str(k): v for k, v in self.raw_paired_deltas.items()}
        if self.baseline is not None:
            d["baseline"] = self.baseline.to_dict()
        if self.candidate is not None:
            d["candidate"] = self.candidate.to_dict()
        return d


@dataclass
class SeedcheckReport:
    timestamp: str
    mode: str
    overall_status: str
    environment: dict[str, Any] = field(default_factory=dict)
    protocol: ProtocolManifest | None = None
    determinism: DeterminismAudit | None = None
    trials: list[SeedTrialRecord] = field(default_factory=list)
    comparison: ComparisonSummary | None = None
    notes: list[str] = field(default_factory=list)
    tool: str = PROJECT_NAME
    alias: str = ALIAS
    version: str = VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "alias": self.alias,
            "version": self.version,
            "timestamp": self.timestamp,
            "mode": self.mode,
            "overall_status": self.overall_status,
            "environment": self.environment,
            "protocol": self.protocol.to_dict() if self.protocol else None,
            "determinism": self.determinism.to_dict() if self.determinism else None,
            "trials": [t.to_dict() for t in self.trials],
            "comparison": self.comparison.to_dict() if self.comparison else None,
            "notes": list(self.notes),
        }
