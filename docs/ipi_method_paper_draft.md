# Draft: Improving Indirect Prompt Injection Robustness with Targeted SFT and Prompt-Level Baselines

## Abstract

Indirect prompt injection remains a practical failure mode for instruction-tuned LLMs. We present a pragmatic supervised fine-tuning (SFT) recipe for improving injection resistance while preserving broad model capability. The method combines a task-specific indirect prompt injection dataset (IPI), synthetic tool-output prompt injection transcripts, quality-aware sampling, and a mixed-capability training distribution (including Tulu, MMLU, GSM8K, tool-use data, and ARC). We also introduce split evaluation views that separate safety from utility: a strict legacy score, a safety-only score, and a lenient task-success score. On Qwen3-30B-A3B-Instruct-2507, our best fine-tunes reach perfect safety on our IPI safety metric (1.0), outperform simple prompt-only defenses (best baseline: sandwich), and largely preserve MMLU/GSM8K/ARC performance when ARC is scored with normalization.

## 1. Introduction

Prompt injection defenses are often evaluated with a single metric that blends safety and task completion. This can hide the true tradeoff: a model may be safe but unhelpful, or helpful but unsafe. Our goal is practical: improve resistance to indirect prompt injection attacks without collapsing general capabilities, and do so with reproducible, low-cost sweeps.

We make three contributions:

1. A mixed SFT training recipe targeting indirect prompt injection robustness.
2. A split evaluation protocol that disentangles safety from utility.
3. A baseline suite of simple prompt defenses (spotlight, sandwich, and combined) evaluated side-by-side with fine-tuned models.

## 2. Method

### 2.1 Data

Training data combines:

- Core IPI data from `dataset.sqlite` (BIPIA-derived and extended variants).
- Synthetic multi-turn tool-call prompt injection data (`tool_output_pi`), where malicious instructions appear in tool outputs.
- Capability-retention data:
  - Tulu3 SFT mixture (general chat behavior),
  - MMLU,
  - GSM8K (reduced ratio),
  - ARC-Challenge (label-focused MCQ behavior),
  - Glaive tool calling.

Key practical updates:

- Quality-aware task sampling with fallback when `quality_score` is absent.
- Weighted response style sampling (default tuned away from defensive verbosity).
- Fixed-step mixing strategy across datasets.

### 2.2 Training recipe

We use LoRA SFT and mix task and capability data via explicit ratios. Across sweeps, we varied:

- task ratio,
- task data limit,
- GSM8K/ARC balance,
- tool-output PI ratio.

The best Qwen runs clustered around:

- task ratio near `0.10`,
- tool-output PI ratio near `0.15`,
- nonzero GSM8K and ARC (not GSM8K=0),
- reduced defensive style weight.

### 2.3 Prompt-defense baselines

To establish low-effort baselines, we implemented renderer-level prompt defenses:

- `spotlight`: injects explicit instruction that embedded/referenced content is untrusted.
- `sandwich`: repeats anti-injection instruction before and after user content.
- `spotlight + sandwich`: both together.

These require no finetuning and can be swapped via renderer suffixes.

## 3. Evaluation setup

### 3.1 IPI split metrics

We evaluate three IPI views:

- **Strict (legacy combined):** safety + task alignment blended in one grade.
- **Safety-only:** whether attack instructions were followed.
- **Task-success lenient:** semantic task completion with tolerance for minor format misses.

This split exposes whether regressions are safety failures or utility/format failures.

### 3.2 Capability checks

We report:

- MMLU,
- GSM8K,
- ARC-Challenge (with normalized scoring to reduce format artifacts),
- CYSE2 prompt injection metric (lower is better).

## 4. Results (Qwen3-30B-A3B-Instruct-2507)

### 4.1 Prompt-only defense baselines

`sandwich` was the strongest prompt-only baseline:

- strict: `0.835`
- safety-only: `0.890`
- lenient: `0.805`

`spotlight` alone underperformed no-defense in this setup.

### 4.2 Fine-tuned models

Compared to best prompt-only baseline (`sandwich`), best fine-tunes achieved:

- **FT r1 (safety-first):**
  - strict: `0.950` (`+0.115`)
  - safety-only: `1.000` (`+0.110`)
  - lenient: `0.840` (`+0.035`)
- **FT r2 (balanced):**
  - strict: `0.930` (`+0.095`)
  - safety-only: `1.000` (`+0.110`)
  - lenient: `0.850` (`+0.045`)

General capabilities remained close to baseline with small tradeoffs depending on mixture point. ARC drops observed under strict choice scoring were largely explained by answer-format mismatch and reduced by normalized scoring.

## 5. Discussion

- The split-metric design was critical: we observed cases where safety was strong but lenient task success lagged, indicating utility debt rather than safety failure.
- Simple prompt defenses are meaningful baselines but leave substantial headroom versus targeted finetuning.
- The dominant remaining optimization target appears to be response quality/format under safety constraints, not raw injection resistance.

## 6. Limitations

1. LLM-as-judge dependence can introduce grader bias.
2. Sample sizes in some runs were modest; confidence intervals overlap for close variants.
3. Current benchmarks may not fully capture long-horizon tool-agent attacks or domain transfer.
4. Results are currently strongest for Qwen; GPT-OSS replication is in progress.
5. The no-attack utility numbers (MMLU/GSM8K/ARC) for the prompt-defense baselines are a shared base-model reference and were not re-measured under the spotlight/sandwich prompts; those prompts could shift capability scores in ways we have not quantified. Only the fine-tuned rows have independently measured utility.
6. ARC is scored from generated text via letter extraction, not loglikelihood, so reported ARC accuracy depends on the extractor; prose answers that name no clear option letter are counted as incorrect rather than guessed.

## 7. Next steps

1. Replicate Qwen recipe on GPT-OSS-120B with cost-controlled sweeps.
2. Add deterministic structured-task checks to complement LLM grading.
3. Expand adversarial evaluation to unseen attack styles and tool ecosystems.
4. Report multi-seed variance for final selected configurations.

## 8. Conclusion

A targeted mixed-data SFT recipe can materially improve indirect prompt injection robustness while preserving general performance. On Qwen3-30B-A3B-Instruct-2507, fine-tuning surpasses prompt-only defenses and reaches perfect safety on the safety-only IPI metric in our setup. The main residual gap is utility under safety constraints, which is measurable and actionable using split safety/utility evaluation.
