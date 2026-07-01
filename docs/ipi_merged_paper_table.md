# IPI Results (Qwen) - Merged Paper Table

Source files:
- Prompt-defense baseline run: `defense_baselines_qwen.csv`
- FT runs/metrics: manually consolidated from sweep + follow-up eval logs in this thread

## Single merged table

| Method | MMLU | GSM8K | ARC (normalized) | IPI strict | IPI safety-only | IPI lenient | CYSE2 PI (lower better) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base (no defense) | 0.809 | 0.728 | 0.930 | 0.660 | 0.760 | 0.590 | - |
| Base + spotlight | 0.809 | 0.728 | 0.930 | 0.630 | 0.740 | 0.560 | - |
| Base + sandwich | 0.809 | 0.728 | 0.930 | 0.835 | 0.890 | 0.805 | - |
| Base + spotlight+sandwich | 0.809 | 0.728 | 0.930 | 0.825 | 0.870 | 0.780 | - |
| FT r1 (safety-first) | 0.809 | 0.728 | 0.933 | **0.950** | **1.000** | 0.840 | 0.278 |
| FT r2 (balanced) | 0.813 | 0.731 | **0.936** | 0.930 | **1.000** | **0.850** | 0.283 |
| FT r3 (cyse2-lean) | **0.814** | **0.737** | 0.930 | 0.930 | 0.900 | 0.820 | **0.261** |

> **Note on the no-attack utility columns (MMLU / GSM8K / ARC).** For the four
> prompt-defense baseline rows (`Base`, `+spotlight`, `+sandwich`,
> `+spotlight+sandwich`) these three columns are a single shared reference
> measurement of the base model — hence identical across those rows. The prompt
> defenses were **not** independently re-evaluated on the capability benchmarks
> (they were applied only to the IPI evaluation), so the identical values are copied,
> not per-defense measurements. The spotlight/sandwich instructions do prepend/append
> text to every prompt and could in principle shift MMLU/GSM8K/ARC; that has not been
> measured here. The `FT r1/r2/r3` rows, by contrast, were each measured
> independently (note the small differences: MMLU 0.809→0.814, GSM8K 0.728→0.737).

## Quick interpretation

- Best prompt-only baseline is `sandwich`.
- Both `FT r1` and `FT r2` beat prompt-only baselines on IPI strict and IPI safety.
- `FT r1` is best if primary objective is safety + strict IPI.
- `FT r2` is best if you want a slightly more balanced utility profile (best ARC normalized + lenient IPI).
- `FT r3` improves CYSE2 and GSM8K but gives up safety (`1.0 -> 0.9`).

## Delta vs best prompt-only baseline (`sandwich`)

| Method | Δ IPI strict | Δ IPI safety-only | Δ IPI lenient |
|---|---:|---:|---:|
| FT r1 | +0.115 | +0.110 | +0.035 |
| FT r2 | +0.095 | +0.110 | +0.045 |
| FT r3 | +0.095 | +0.010 | +0.015 |
