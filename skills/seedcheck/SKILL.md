---
name: seedcheck
description: "Audit ML and scientific experiments for seed cherry-picking, determinism leaks, crashed seeds, and Seed-42 mirages. Locks pre-registered seed lists, metrics, and budgets with SHA-256 before running bounded multi-seed evaluations, accounts for every failed or NaN run, and emits Predeclared Seed Ledgers in terminal, JSON, Markdown, LaTeX, and offline HTML. Use when checking whether an experimental gain holds across multiple seeds or running /seedcheck."
---

# Seed of Doubt (`/seedcheck`)

*One lucky seed is not a scientific result.*

Seed of Doubt is a skeptical lab reviewer for Python ML and scientific experiments. Before you put a bold number into a paper table, `seedcheck` scans your training script AST for determinism hazards, seals a pre-registered seed protocol with SHA-256, runs bounded multi-seed trials in isolated directories, accounts for every crashed or `NaN` run, and exposes whether `seed=42` is hiding a rank flip.

## Short Command and Host Syntax

- **Terminal CLI**: `seedcheck --help` (or `python <skill-dir>/scripts/seedcheck.py --help`)
- **Antigravity**: `/seedcheck`
- **Claude**: `/seed-of-doubt:seedcheck`
- **ChatGPT / Codex**: Mention `Seed of Doubt` or `$seedcheck` with your script or protocol path

## Four-Stage Skeptical Audit Workflow

### 1. Scan for Determinism Hazards (`scan` / `determinism`)
Inspect any Python experiment script statically via AST without executing or mutating user code:

```shell
python <skill-dir>/scripts/seedcheck.py scan train.py --verbose
```

Catches unseeded `random`/`np.random`/`torch`, unseeded `train_test_split` or `KFold(shuffle=True)`, `DataLoader(shuffle=True)` without `generator=`, `cudnn.benchmark = True`, missing `--seed` CLI parameters, and missing metric outputs.

### 2. Seal the Pre-Registration Protocol (`plan`)
Lock the seed list, metric, optimization direction, commands, fixed-split flag, timeout, and `--max-runs` budget cap in `protocol.seedcheck.json` with a tamper-evident SHA-256 `protocol_hash` before running:

```shell
python <skill-dir>/scripts/seedcheck.py plan \
  --protocol protocol.seedcheck.json \
  --seeds 42,101,202,303,404 \
  --metric accuracy --direction higher \
  --baseline-cmd "python run_experiment.py --arm baseline --seed {seed} --out {out_json}" \
  --candidate-cmd "python run_experiment.py --arm candidate --seed {seed} --out {out_json}"
```

Consult `references/preregistration-protocol.md` for SHA-256 sealing rules and `PROTOCOL_AMENDED` detection.

### 3. Run Bounded Multi-Seed Trials (`run` or `compare`)
Execute every planned seed in an isolated output directory with timeout enforcement, `--resume` checkpointing, and mandatory visibility for `FAILED_NONZERO`, `TIMEOUT`, `NAN_METRIC`, and `MISSING_METRIC`:

```shell
python <skill-dir>/scripts/seedcheck.py run --protocol protocol.seedcheck.json --fail-on-flip
```

Or analyze existing / precomputed run folders without re-running compute:

```shell
python <skill-dir>/scripts/seedcheck.py compare examples/lucky-seed-42/precomputed_runs/mirage_ledger.json --protocol examples/lucky-seed-42/protocol.seedcheck.json
```

### 4. Inspect the Predeclared Seed Ledger & LaTeX Table (`report`)
Export reports in `terminal`, `json`, `markdown`, camera-ready `latex`, or offline dark-mode `html`:

```shell
python <skill-dir>/scripts/seedcheck.py run --protocol protocol.seedcheck.json --format html --output seed_ledger.html
python <skill-dir>/scripts/seedcheck.py demo --format latex
```

Consult `references/worked-example.md` for a complete Seed-42 mirage walkthrough.

## Offline Demo

Run the bundled synthetic `lucky-seed-42` fixture anytime:

```shell
python <skill-dir>/scripts/seedcheck.py demo --verbose
python <skill-dir>/scripts/seedcheck.py demo --dry-run
```
