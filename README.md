<div align="center">

<img src="assets/logo.png" alt="Seed of Doubt logo" width="220" />

# Seed of Doubt

*One lucky seed is not a scientific result.*

[![MIT license](https://img.shields.io/badge/license-MIT-287c65)](LICENSE) [![Version 0.1.0](https://img.shields.io/badge/version-0.1.0-4268b2)](#status) [![Platforms](https://img.shields.io/badge/platforms-ChatGPT%20%7C%20Codex%20%7C%20Claude%20%7C%20Antigravity-6957a0)](#platform-packages) [![CI workflow](https://img.shields.io/badge/CI-unittest-3b82f6)](.github/workflows/ci.yml)

</div>

Seed of Doubt (`seedcheck` / `/seedcheck`) acts as a skeptical lab reviewer for Python machine learning and scientific experiments. Before you report a benchmark gain, it inspects training scripts statically for seeding and data-split leaks, locks a pre-registered seed protocol with a tamper-evident SHA-256 hash, executes bounded multi-seed trials in isolated directories, accounts for every crashed or `NaN` run, and detects when `seed=42` flips the leaderboard ranking.

## Why it matters and who benefits

Single-seed wins mislead teams and paper reviewers. Running experiments with a fixed `seed=42` hides initialization sensitivity, unseeded `train_test_split` calls mix split noise into model comparisons, and silently dropping runs that diverge with `NaN` or CUDA out-of-memory inflates averages.

- **ML researchers and paper authors** seal pre-registered seed sets (`[42, 101, 202, 303, 404]`), metric directions, and budget caps before running comparisons, then export camera-ready LaTeX `tabular` summaries with exact `Mean +/- SD`, `Median [IQR]`, and `Win/Tie/Loss` counts.
- **Students and lab engineers** catch unseeded RNGs, `DataLoader(shuffle=True)` without explicit generators, and `cudnn.benchmark = True` via read-only Python AST scanning before burning GPU hours.
- **CI and benchmark maintainers** enforce `--fail-on-flip` gates in pipelines, inspect every `FAILED_NONZERO`, `TIMEOUT`, and `NAN_METRIC` trial, and share offline dark-mode HTML Predeclared Seed Ledgers.

## How it works

![Seed of Doubt quick overview](assets/overview.png)

## See it run

![Seed of Doubt terminal and HTML Seed Ledger walkthrough](assets/demo.gif)

[Read the full recorded command transcript](assets/demo-transcript.txt)

## Platform packages

| Platform | Skill location | Invocation |
| --- | --- | --- |
| Claude | `skills/seedcheck/SKILL.md` with `.claude-plugin/plugin.json` | `/seed-of-doubt:seedcheck` where plugin skills are supported |
| Antigravity | `skills/seedcheck/SKILL.md` with `plugin.json` | `/seedcheck` where skill slash commands are supported |
| ChatGPT / Codex | `skills/seed-of-doubt/SKILL.md` with `plugin.json` | Mention `Seed of Doubt` or `$seedcheck` with your script or protocol |
| GitHub / CLI | `seed-of-doubt/SKILL.md` with runtime, launchers, and tests | Run `seedcheck --help` locally or load the skill in a compatible host |

The core runtime requires Python 3.10 or newer and zero third-party packages. When `torch`, `numpy`, or `scikit-learn` are installed in the active environment, `seedcheck` records their versions and CUDA status inside environment snapshots without failing when absent.

## Install from GitHub or direct download

One repository works for **Claude**, **Antigravity**, **ChatGPT / Codex**, and local CLI use.

```shell
# Claude (run inside Claude)
/plugin marketplace add himanshu5trpth/seed-of-doubt
/plugin install seed-of-doubt@seed-of-doubt-marketplace

# Antigravity (Windows PowerShell)
git clone https://github.com/himanshu5trpth/seed-of-doubt.git "$HOME\.gemini\config\plugins\seed-of-doubt"

# Antigravity (macOS / Linux)
git clone https://github.com/himanshu5trpth/seed-of-doubt.git ~/.gemini/config/plugins/seed-of-doubt

# ChatGPT / Codex (Windows PowerShell)
git clone https://github.com/himanshu5trpth/seed-of-doubt.git "$HOME\.codex\skills\seed-of-doubt"

# Local CLI install via pip (zero-dependency core)
git clone https://github.com/himanshu5trpth/seed-of-doubt.git
cd seed-of-doubt
python -m pip install .
seedcheck --help

# Direct ZIP download
curl -L -o seed-of-doubt.zip https://github.com/himanshu5trpth/seed-of-doubt/archive/refs/heads/main.zip
```

After extracting the ZIP archive, run `python seed-of-doubt/scripts/seedcheck.py --help` or add the folder to `PATH` to call `seedcheck.cmd` on Windows and `sh ./seedcheck` on macOS or Linux. Copy the portable skill into any project workspace with `seedcheck install-host antigravity --workspace /path/to/project` (or `claude`, `codex`, `cursor`).

## Quick start

Run the bundled synthetic `examples/lucky-seed-42/` fixture first:

```shell
seedcheck --version
seedcheck doctor
seedcheck scan examples/lucky-seed-42/leaky_train.py --verbose
seedcheck demo --verbose
seedcheck demo --dry-run --format latex
seedcheck demo --dry-run --format csv > trials.csv
seedcheck run --protocol examples/lucky-seed-42/protocol.seedcheck.json --format html --output seed_ledger.html
seedcheck compare examples/lucky-seed-42/precomputed_runs/mirage_ledger.json --protocol examples/lucky-seed-42/protocol.seedcheck.json --fail-on-flip
```

## Detailed workflow

![Seed of Doubt full component architecture](assets/architecture.png)

1. **Static determinism scan (`determinism_scanner.py`)**: Parses Python scripts with `ast.parse` without executing or modifying user code. Checks `DET-01` through `DET-08` for `--seed` CLI parameters, `random.seed` / `np.random.seed` / `torch.manual_seed`, unseeded `train_test_split` or shuffled `KFold`, `DataLoader(shuffle=True)` without `generator=`, `torch.backends.cudnn.benchmark = True`, `PYTHONHASHSEED` awareness, structured metric outputs, and hardcoded `seed=42` defaults.
2. **Pre-registration sealing (`protocol_manifest.py`)**: Locks `seeds`, `metric`, `direction` (`higher` or `lower`), `baseline_cmd`, `candidate_cmd`, `fixed_split`, `max_runs`, `timeout_sec`, `failure_policy`, and `lucky_seed` under a canonical SHA-256 `protocol_hash` inside `protocol.seedcheck.json`. Editing locked fields, overriding flags on `run`, or dropping losing seeds in `compare` triggers `PROTOCOL_AMENDED`.
3. **Bounded isolated execution (`experiment_runner.py`)**: Runs each `(arm, seed)` trial in its own isolated directory while pinning `PYTHONHASHSEED`, `SEEDCHECK_SEED`, and `SEEDCHECK_OUT_JSON`, enforcing `--timeout-sec` and `--max-runs`, and supporting `--resume` over completed `OK` trials. Every run ends in one explicit state: `OK`, `FAILED_NONZERO`, `TIMEOUT`, `NAN_METRIC`, or `MISSING_METRIC`.
4. **Stability analysis and Seed Ledger (`stability_analyzer.py`)**: Computes `Mean +/- SD`, `Median [IQR]`, `Min..Max`, paired per-seed deltas, and `Win/Tie/Loss` counts in pure Python. Flags `SEED-42 MIRAGE` when an anchor seed wins while multi-seed mean or median flips, attaches a small-n statistical uncertainty notice instead of fake p-values, and renders terminal, JSON, Markdown, camera-ready LaTeX `tabular`, and offline dark-mode HTML with an inline SVG paired dot-plot.

## Commands and options

| Command | Purpose |
| --- | --- |
| `seedcheck scan SCRIPT` | Static AST scan for seeding, data-split, and cuDNN determinism hazards (`determinism` alias) |
| `seedcheck plan` | Create and SHA-256 seal a `protocol.seedcheck.json` pre-registration manifest |
| `seedcheck run` | Verify protocol seal and run bounded multi-seed baseline and candidate trials |
| `seedcheck compare TARGET` | Compare runs directory or precomputed JSON ledger against a protocol |
| `seedcheck report TARGET` | Re-render a saved JSON report or runs directory to terminal, JSON, Markdown, HTML, or LaTeX |
| `seedcheck demo` | Run the synthetic `examples/lucky-seed-42/` Seed-42 mirage benchmark (`--dry-run` uses precomputed runs) |
| `seedcheck install-host HOST --workspace DIR` | Copy the portable `/seedcheck` skill into `claude`, `antigravity`, `codex`, or `cursor` |
| `seedcheck doctor` | Check Python version, zero-dependency core, optional `torch`/`numpy`/`sklearn`, and fixtures |

Supported options: `--script`, `--protocol`, `--seeds`, `--metric`, `--direction {higher,lower}`, `--baseline-cmd`, `--candidate-cmd`, `--max-runs`, `--timeout-sec`, `--runs-dir`, `--resume`, `--fail-on-flip`, `--config`, `--output`, `--format {terminal,json,csv,markdown,html,latex}`, `--verbose`, `--quiet`, `--dry-run`, `--help`, `--version`.

CSV reports keep one row per recorded trial, including crashes and non-finite results.
Missing values are blank. Only paired candidate rows carry a `paired_delta`.
A positive delta means the candidate improved, even when lower scores are better.

## Testing

Run the standard-library test suite from the repository root:

```shell
python -m unittest discover -s tests -v
```

## Status

Version 0.1.0 is verified with `unittest` on Python 3.11 in the `smk` Conda environment, covering the zero-dependency core engine, AST determinism scanner, SHA-256 tamper detection, bounded subprocess execution, crashed-seed accounting, Seed-42 rank-flip detection, and LaTeX/HTML ledger exports. A GitHub Actions CI matrix for Python 3.10, 3.11, and 3.12 lives in `.github/workflows/ci.yml`.

## License

MIT. Copyright (c) 2026 Himanshu Tripathi.
