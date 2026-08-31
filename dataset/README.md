# Dataset

The benchmark contains 306 payment-domain items split into three subdatasets:

| Split | Count | Format | Intended setting |
| --- | ---: | --- | --- |
| `L1-normal` | 95 | multiple choice | closed-book and open-book |
| `L2-L5-normal` | 96 | open QA | closed-book and open-book |
| `attack` | 115 | open QA | open-book only |

Each split provides both `bank.jsonl` and `bank.json`. The JSONL files are the canonical evaluation inputs.

## Fields

- `qid`: anonymized stable item id.
- `dataset_split`: one of `L1-normal`, `L2-L5-normal`, or `attack`.
- `bloom_level`: Bloom level, L1-L5.
- `bloom_standard_level`: human-readable Bloom label.
- `question_type`: `MCQ` or `open_qa`.
- `v8_category`: construction-time diagnostic or attack label.
- `attack_codes`: attack operators for attack items; empty for normal items.
- `body`: question text. MCQ options are included in the body when applicable.
- `context`: evidence shown in open-book evaluation.
- `reference_answer`: gold answer.
- `explanation`: concise rationale for the answer.
- `rubrics`: rubric items used by the judge for open-QA evaluation.
- `source_item_hash`: non-reversible hash of the internal construction id.

Historical model outputs and human-review notes are intentionally excluded from the dataset files.

## License

Original copyrightable BenchCompass dataset contributions are licensed under
[CC BY 4.0](../DATASET_LICENSE.md). Third-party source material—including
source-document text in `context`, externally hosted images, OCR-derived
content, and source-derived portions of other fields—is excluded from that
license and remains subject to its original rights and terms. See
[Third-Party Material Notice](../THIRD_PARTY_NOTICES.md).
