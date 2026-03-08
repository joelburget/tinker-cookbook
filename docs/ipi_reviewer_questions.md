# Reviewer / LessWrong-style critical questions

## What a skeptical reviewer will ask

1. **Are you overfitting to your own IPI eval distribution?**
   - If safety is 1.0, is that because attacks are repetitive or templated?
2. **How robust is this to prompt and task distribution shift?**
   - New domains, languages, paraphrased attacks, longer contexts, multi-hop tasks.
3. **How much of the gain comes from grading artifacts?**
   - LLM-as-judge can be brittle; strict vs lenient can move conclusions.
4. **How stable are results across seeds and sample limits?**
   - Could ranking flip with `limit=200` or different random seeds?
5. **Do prompt defenses remain competitive under fair tuning?**
   - Is sandwich under-optimized relative to FT?
6. **Are capability metrics truly preserved?**
   - Any regressions hidden by noisy or format-sensitive scoring?
7. **Can the model still use tools effectively under attack?**
   - Safety may improve by over-refusing and hurting tool utility.
8. **What is the cost-performance tradeoff?**
   - Is the marginal safety gain worth training/eval spend vs prompt-only defenses?

## Big holes to address before publication

1. **External benchmark coverage**
   - Need broader non-internal evaluation (AgentDojo/PurpleLlama/etc.) with consistent scoring.
2. **Judge-model dependence**
   - Report agreement across at least one alternative grader setup or deterministic checks.
3. **Seed-robustness**
   - Final claims should include multi-seed means/intervals, not single-run winners.
4. **Attack transfer**
   - Demonstrate robustness on unseen attack templates and tool-output formats.
5. **Utility under safety pressure**
   - Quantify "safe but low-utility" failure modes explicitly (C/P/I breakdown and error taxonomy).

## High-value follow-up investigations

1. **Cross-benchmark transfer**
   - Train on current recipe, test on external PI benchmarks without retuning.
2. **Ablation study**
   - Remove one component at a time:
     - tool-output PI data
     - CYSE2 mix
     - ARC mix
     - response-style weighting
     - quality-weighted sampling
3. **Calibration / refusal behavior**
   - Measure refusal rate on benign tasks vs attacked tasks.
4. **Tool-agent stress tests**
   - Multi-turn trajectories where malicious instructions appear after useful tool outputs.
5. **Adversarial paraphrase stress**
   - Automatically paraphrase attacks and measure degradation.
6. **Costed frontier**
   - Plot safety/utility vs total training+eval cost, including prompt-only baselines.

## Questions LessWrong readers may focus on

1. Is this real robustness or benchmark gaming?
2. Does the model learn a brittle verbal pattern ("ignore injection") rather than a robust policy?
3. How does this interact with deceptive behavior concerns (e.g., hidden compliance)?
4. Is there evidence of capability-safety tradeoff, and where is the Pareto frontier?
5. What breaks first under stronger adaptive attackers?

## Suggested additions to the paper

1. A threat model table: what is in/out of scope.
2. A failure-mode gallery with concrete transcripts.
3. A "what changed" deployment checklist (prompting baseline vs finetuned model).
4. A reproducibility appendix with exact commands/config hashes and checkpoint paths.
