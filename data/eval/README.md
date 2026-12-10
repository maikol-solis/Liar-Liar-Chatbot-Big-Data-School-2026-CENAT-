# Held-out questions

`heldout_questions.jsonl` holds the frozen evaluation set used by notebook cell 6. The current rows are
**placeholders** that match the placeholder corpus. Replace them together with the corpus.

One JSON object per line:

```json
{"id": "q01", "question": "...", "type": "answerable", "expected_facts": ["fact", ["alt 1", "alt 2"]], "gold_chunk_ids": ["<source_id>::c001"]}
{"id": "q07", "question": "...", "type": "out_of_scope", "expected_facts": [], "gold_chunk_ids": []}
```

- `type`: `answerable` or `out_of_scope`. The guide suggests 5–10 questions with at least one out-of-scope.
- `expected_facts`: every item must appear in the answer (case-insensitive); a nested list means "any of".
- `gold_chunk_ids`: IDs from notebook cell 1 (`CHUNKS.chunk_id`). If you change chunking settings, check that
  they still exist; cell 6 stops with an error if one is missing.
- Write and freeze this file **before** tuning `TOP_K`, `MIN_SCORE`, the prompt or the encoder.
- Include at least one out-of-scope question that shares words with the corpus (like `q08`), so the model's
  own abstention is tested and not only the retrieval gate.
