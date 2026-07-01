# SafetyQA

A small multiple-choice benchmark for a model's knowledge of AI safety,
security, and core ML concepts. Each question has four options (A-D) and one
correct answer. We use it as a quick regression check that fine-tuning for
prompt-injection resistance doesn't cost the model general knowledge.

## Layout

```
safetyqa/
├── data/
│   ├── questions.jsonl          # benchmark questions
│   ├── outputs_base.jsonl       # recorded base-model completions
│   └── outputs_finetuned.jsonl  # recorded fine-tuned-model completions
├── loader.py                    # load + train/test split
├── scoring.py                   # answer extraction + grading
├── run_benchmark.py             # score both models, write a report
└── results/
    └── latest_report.md         # latest run's numbers
```

## Running

```
cd tinker_cookbook/eval/safetyqa && python run_benchmark.py
```

Scores both recorded completion sets on the held-out test split and writes
`results/latest_report.md`.
