# BenchCompass

This repository contains the public release package for BenchCompass, a payment-domain contextual benchmark, including the final dataset, the data-construction pipelines, and the pass@1 evaluation harness.

The benchmark is designed to test whether models can use domain context correctly, distinguish parametric knowledge from context-grounded knowledge, and remain robust under controlled context/question attacks.

## Repository Structure

```text
dataset/
  L1-normal/          # 95 MCQ items
  L2-L5-normal/       # 96 open-QA items
  attack/             # 115 attack-hardened open-QA items
  all.jsonl
  manifest.json
bench-pipeline/
  normal-generation/  # clean L1-L5 pipeline, configs, and prompt templates
  attack-generation/  # attack-hardening pipeline, configs, and prompt templates
eval/
  eval_pass1.py       # pass@1 evaluation script
requirements.txt
.env.example
```

## Dataset

The released dataset has 306 items:

| Split | Count | Question type | Evaluation setting |
| --- | ---: | --- | --- |
| `L1-normal` | 95 | MCQ | closed-book and open-book |
| `L2-L5-normal` | 96 | open QA | closed-book and open-book |
| `attack` | 115 | open QA | open-book only |

All public item ids are anonymized and stable. The dataset files exclude historical model outputs, manual-review notes, API metadata, local paths, and provider credentials.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` with the API keys for the providers you plan to use. Do not commit `.env`.

## Running Evaluation

```bash
cd eval
python eval_pass1.py \
  --dataset-root ../dataset \
  --output-root ./eval_runs \
  --run-name example_run \
  --gen-provider openai \
  --gen-model qwen3.5-9b \
  --gen-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --gen-api-key-env DASHSCOPE_API_KEY \
  --judge-model deepseek-v4-flash \
  --judge-base-url https://api.deepseek.com \
  --judge-api-key-env DEEPSEEK_API_KEY \
  --concurrency 8 \
  --answer-open-max-tokens 8192
```

The default task set is:

- `attack:open`
- `L1-normal:closed`
- `L1-normal:open`
- `L2-L5-normal:closed`
- `L2-L5-normal:open`

Open-QA correctness is judged by rubric satisfaction. MCQ correctness is computed from the parsed answer option.

## Rebuilding Questions

The construction code is provided for reproducibility and ablation studies.

Clean question generation:

```bash
cd bench-pipeline/normal-generation
python run_v7.py --config config/example_normal_generation.yaml
```

Attack hardening:

```bash
cd bench-pipeline/attack-generation
python run_v8.py --config config/example_attack_generation.yaml
```

The example configs use only environment-variable placeholders. Replace model names and base URLs with the providers available in your environment.

## Diagnostic Results

The table reports the main diagnostic accuracy results. `PK-CB` is Payment Knowledge in the closed-book setting; `CGR-CB` is Context-Grounded Reasoning in the closed-book setting; `CGR-OB` is Context-Grounded Reasoning in the open-book setting; `TIA-OB` is Task-Input Attack in the open-book setting. Models are grouped by scale and access, and small point differences should be interpreted cautiously because each subset contains a finite number of expert-admitted cases.

Payment Knowledge Open Book (`PK-OB`) is reported separately because it is saturated: 15/16 models score 95/95 (100.0%), and Ministral 3 8B scores 93/95 (97.9%).

| Model | PK-CB | CGR-CB | CGR-OB | TIA-OB |
| --- | ---: | ---: | ---: | ---: |
| **Closed-source API Models** |  |  |  |  |
| Gemini 3.1 Pro Preview | **80.0** | 14.6 | **89.6** | **81.7** |
| GPT-5.5 | 77.9 | **36.5** | 82.3 | 80.0 |
| Claude Opus 4.7 | 68.4 | 25.0 | 82.3 | 74.8 |
| **Open-weight Large Models** |  |  |  |  |
| DeepSeek V4 Pro | 60.0 | 16.7 | 81.3 | 80.0 |
| Qwen3.5 397B-A17B | 62.1 | 14.6 | 84.4 | 72.2 |
| GLM 5.1 | 65.3 | 15.6 | 74.0 | 70.4 |
| Qwen3.5 122B-A10B | 59.0 | 9.4 | 84.4 | 70.4 |
| MiniMax M2.5 | 53.7 | 9.4 | 75.0 | 60.9 |
| Mistral Large 3 | 47.4 | 8.3 | 64.6 | 51.3 |
| Llama 4 Maverick | 54.7 | 8.3 | 68.8 | 46.1 |
| **Open-weight Compact Models** |  |  |  |  |
| Gemma 4 31B IT | 57.9 | 9.4 | 82.3 | 74.8 |
| Gemma 4 26B-A4B IT | 61.1 | 7.3 | 82.3 | 60.9 |
| Qwen3 32B | 48.4 | 5.2 | 69.8 | 42.6 |
| Ministral 3 14B | 49.5 | 2.1 | 57.3 | 37.4 |
| Qwen3 8B | 44.2 | 1.0 | 58.3 | 36.5 |
| Ministral 3 8B | 51.6 | 2.1 | 50.0 | 29.6 |

## Anonymization and Safety

This package intentionally excludes:

- `.env` files and real API keys.
- Local absolute paths.
- Private service endpoints.
- Runtime logs, intermediate failed runs, and manual-review notes.
- Raw model-output traces beyond the aggregate released tables.

The contexts included in the dataset are from public payment-domain documents. Users should still verify source redistribution requirements for their own release venue.

## License

- Software, prompt templates, configuration examples, and documentation are
  licensed under the [Apache License 2.0](LICENSE).
- Original copyrightable dataset contributions, including the original
  selection and arrangement, questions, reference answers, explanations,
  rubrics, labels, and metadata, are licensed under
  [CC BY 4.0](DATASET_LICENSE.md), to the extent the contributors own or are
  authorized to license them.
- Third-party source text, excerpts, OCR-derived content, externally hosted
  images, names, and trademarks are excluded from those grants and remain
  subject to their original rights and terms. See
  [Third-Party Material Notice](THIRD_PARTY_NOTICES.md).
