# Release Audit

Release target: `ant-intl/BenchCompass`

## Dataset Counts

| Split | Count |
| --- | ---: |
| `L1-normal` | 95 |
| `L2-L5-normal` | 96 |
| `attack` | 115 |
| Total | 306 |

## Included Artifacts

- Final dataset files under `dataset/`.
- Clean question-construction code under `bench-pipeline/normal-generation/`.
- Attack-hardening code under `bench-pipeline/attack-generation/`.
- Pass@1 evaluation harness under `eval/`.
- Aggregate diagnostic result table in the top-level `README.md`.

## Excluded Artifacts

- `.env` files and real provider credentials.
- Standalone evaluation result files under `eval/results/`.
- Local run logs and intermediate experiment outputs.
- Manual-review notes and raw historical model traces in the released dataset files.
- Local absolute paths and private service endpoints.

## Checks Performed

- Python syntax check passed for `bench-pipeline/` and `eval/`.
- CLI help check passed for `eval/eval_pass1.py`, `run_v7.py`, and `run_v8.py`.
- Dataset required-field check passed for all 306 items.
- Sensitive-pattern scan found no real API keys, local absolute paths, private service endpoints, or private Git remotes.
- Expired authorization query parameters were removed from external OCR image URLs while preserving the released context text and base image paths.
- All Jinja2 templates referenced by the released construction pipelines are included and parse successfully.
- License scope is documented: Apache-2.0 for software and documentation,
  CC BY 4.0 for original dataset contributions, and an explicit exclusion for
  third-party source material.
