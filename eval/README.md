# Evaluation Harness

`eval_pass1.py` runs deterministic pass@1 evaluation over the released splits.

## Evaluation Modes

- `L1-normal`: closed-book and open-book.
- `L2-L5-normal`: closed-book and open-book.
- `attack`: open-book only.

For MCQ items, the evaluator parses one option letter. For open-QA items, the answer is judged against all rubric items by a separate judge model.

## Example

```bash
cp ../.env.example ../.env
python eval_pass1.py \
  --dataset-root ../dataset \
  --output-root ./eval_runs \
  --run-name example_qwen \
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

The script writes per-task `eval_results.jsonl`, per-task `eval_report.md`, and an aggregate report under the selected output directory. The released aggregate diagnostic table is included in the top-level `README.md`.
