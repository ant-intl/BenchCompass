# Normal Question-Construction Pipeline

This folder contains the clean question-construction pipeline used to generate non-attack benchmark items.

## Pipeline Stages

1. Load pre-segmented payment-domain source chunks.
2. Prescreen chunks for evidence quality and questionability.
3. Plan Bloom-level slots across L1-L5.
4. Generate question, reference answer, explanation, and rubric.
5. Run format, evidence, ambiguity, and rubric quality checks.
6. Evaluate each item in closed-book and open-book settings.
7. Assign diagnostic labels and export accepted items.

## Inputs

Place source chunks under `data/`. The recommended JSON format is:

```json
[
  {
    "id": "chunk-001",
    "title": "Source title",
    "content": "Source text used as context."
  }
]
```

## Run

```bash
cp ../../.env.example ../../.env
python run_v7.py --config config/example_normal_generation.yaml
```

The example config uses environment-variable placeholders for all model credentials. Do not hard-code API keys in config files.
