# Attack Question-Construction Pipeline

This folder contains the attack-hardening pipeline. It starts from valid L2-L5 normal items and constructs harder open-book variants by applying structured attack operators.

## Pipeline Stages

1. Load context-rescued normal items from a `bank.jsonl` file.
2. Select attack operators by Bloom level and prior success history.
3. Generate attacked variants while preserving answerability from context.
4. Ask a target model to answer with context.
5. Judge question quality, context sufficiency, and whether the attack succeeded.
6. Update attack-pattern statistics and lessons for subsequent iterations.

## Labels

- `HARD_CASE`: the question is valid and the target model fails in open-book mode.
- `TOO_EASY`: the question is valid and the target model answers correctly.
- `BAD_QUESTION`: the question or attacked context is not suitable for benchmark use.

## Run

```bash
cp ../../.env.example ../../.env
python run_v8.py --config config/example_attack_generation.yaml
```

The attack input is a normal-pipeline `bank.jsonl`. The example config expects it at `input/base_bank.jsonl`.
