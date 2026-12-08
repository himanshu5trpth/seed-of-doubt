# Worked Example: Exposing the `lucky-seed-42` Mirage

This walkthrough uses the bundled synthetic fixture in `examples/lucky-seed-42/`.

## 1. Static Determinism Scan
Run the read-only AST scanner on both scripts:

```shell
seedcheck scan examples/lucky-seed-42/leaky_train.py --verbose
seedcheck scan examples/lucky-seed-42/run_experiment.py
```

`leaky_train.py` triggers `FAIL` on `DET-02` (unseeded `random.random()`), `DET-03` (`torch` imported without `torch.manual_seed`), `DET-04` (`train_test_split` missing `random_state`), and `DET-05` (`torch.backends.cudnn.benchmark = True`). `run_experiment.py` passes seeding and metric checks cleanly.

## 2. Inspect the Sealed Protocol & Run the Mirage Demo
```shell
seedcheck demo --verbose --fail-on-flip
```

Across `[42, 101, 202, 303, 404]` (`accuracy`, higher is better):
- **Anchor `seed=42`**: `baseline=0.8120`, `candidate=0.8460` (`+0.0340` win on seed 42).
- **Seeds `101, 202, 303, 404`**: `candidate` drops to `0.7810, 0.7740, 0.7980, 0.7890`, trailing `baseline` (`0.8190, 0.8240, 0.8160, 0.8210`) on every single remaining seed.
- **Aggregate Summary**:
  - `baseline`: `0.8184 +/- 0.0046` (median `0.8190`, IQR `0.0050`)
  - `candidate`: `0.7976 +/- 0.0285` (median `0.7890`, IQR `0.0170`)
  - `Win/Tie/Loss`: `1 / 0 / 4`, `mean_delta = -0.0208`, `median_delta = -0.0300`.
- **Verdict**: `[FAIL] SEED-42 MIRAGE` with exit code `1` under `--fail-on-flip`.

## 3. Verify a Genuine Multi-Seed Improvement
Run `stable_candidate` against `baseline` under an inline sealed protocol:

```shell
seedcheck run \
  --seeds 42,101,202,303,404 \
  --metric accuracy --direction higher \
  --baseline-cmd "python examples/lucky-seed-42/run_experiment.py --arm baseline --seed {seed} --out {out_json}" \
  --candidate-cmd "python examples/lucky-seed-42/run_experiment.py --arm stable_candidate --seed {seed} --out {out_json}" \
  --fail-on-flip
```

`stable_candidate` wins `5 / 0 / 0` (`0.8434 +/- 0.0042` vs `0.8184 +/- 0.0046`, `mean_delta = +0.0250`) and exits `0` with `[PASS] VERIFIED GAIN`.
