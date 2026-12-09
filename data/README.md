# Data folder

| File | Purpose |
|---|---|
| `customer_feedback.csv` | The supplied 30,000-row dataset. Do not edit in place; every report hashes it. |
| `paraphrase_probe.csv` | 16 author-written sentences with no template overlap. Used as the out-of-template probe. |
| `sample_sanitized.csv` | 20-row deterministic sample (`random_state=42`) of the dataset with `feedback_id` replaced by `sample_id`. Use it to try the bulk-CSV page. |
| `tickets.db` | Local SQLite database created at runtime. Not source data; safe to delete. |

## Source and hash

- Source: supplied with the capstone brief (`docs/project_brief.pdf`). No external provenance is
  recorded, so the permitted-use statement is limited to coursework and portfolio demonstration.
- SHA-256 of `customer_feedback.csv`:
  `f65c8c128daffcef4324a9b0570e132b8eba704842ab6182b615847c1a5c692c`
- Rows 30,000 · columns 9 · unique feedback texts 2,154.

## Privacy

- No names, addresses, emails, phone numbers or payment data are present. The only identifier is
  `feedback_id`.
- `sample_sanitized.csv` keeps the message text because the batch page needs realistic input, but it
  is a copy of the same already-shared capstone data, not new personal data.
- Reports never contain raw text: label-conflict examples use SHA-256 fingerprints
  (`src/data/validation.py::text_fingerprint`).

## Regenerate the sample

```bash
python -c "import pandas as pd; d=pd.read_csv('data/customer_feedback.csv').sample(n=20, random_state=42).reset_index(drop=True); d.insert(0,'sample_id',[f'S{i:02d}' for i in range(1,len(d)+1)]); d.drop(columns=['feedback_id']).to_csv('data/sample_sanitized.csv', index=False)"
```

## Checks

`python src/data/run_quality_report.py` writes `reports/data_quality.json` and `.md`
(schema, nulls, duplicate IDs, label validity, duplicate groups, label conflicts).
