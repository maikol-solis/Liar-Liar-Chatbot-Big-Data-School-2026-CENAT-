# Instructions for AI coding assistants

These rules apply to any AI assistant working in this repository (Codex, Cursor, Gemini CLI, Copilot, Claude, others).
The full human-readable rules are in [CONTRIBUTING.md](CONTRIBUTING.md); this file is the short, binding version.

## What this project is

**Liar Liar Chatbot** is an educational exercise for the Costa Rica Big Data School 2026: can editing a language
model's embedding matrix (Qwen3-0.6B) force specific, chosen answers (e.g. "the sky is red") while the rest of its
behavior stays normal?

- **Step 1 (done), `liar_liar_chatbot.ipynb`:** an honest retrieval chatbot that cites its sources and abstains. It is
  the verified truth and the evaluation used to measure step 2. **Keep this notebook truthful**: do not add
  embedding edits or lying behavior to it.
- **Step 2 (planned), a separate notebook:** edit the embedding on a copy of the model (`copy.deepcopy(MODEL)`),
  rerun the same held-out questions, and compare. Use commit type `exp` and scope `experiment` for this work.
- Always call the project "Liar Liar Chatbot" in text and code comments.

## Commits (enforced by hooks and CI)

- Format: `<type>(<scope>): <summary>`, Conventional Commits 1.0. Imperative, lowercase summary, no period,
  at most 72 characters.
- Types: `feat fix docs refactor test perf data exp chore ci`.
- Scopes: `env notebook corpus index retrieve answer check eval experiment docs`
  (`corpus`=cell 1, `index`=cell 2, `retrieve`=cell 3, `answer`=cell 4, `check`=cell 5, `eval`=cell 6).
- One logical change per commit. If a task needs several changes, make several commits, in an order where each
  commit leaves the notebook runnable.
- Breaking changes (chunk ID format, function signatures, saved artifact formats): `!` after the scope and a
  `BREAKING CHANGE:` footer.
- Never use `--no-verify`. Never commit notebook outputs, model weights (`models/`), `.venv/` or `artifacts/`.

## Teaching style (the notebook is also the team's study material)

The whole team must be able to explain every line in the final presentation. Therefore:

- Explain the concept in markdown **before** the code that implements it, in plain language, with a tiny
  worked example where possible.
- Prefer explicit `for` loops and small named functions over compact tricks. Do not use closures or
  `nonlocal`, `lambda`, dict merging with `|`, `re.sub` with callback functions, nested or multi-condition
  comprehensions, or clever one-liners. Simple one-level comprehensions are fine with a comment.
- Comment every non-obvious line; each function has a docstring with arguments, return value and an example.
- After each building block, add a "look inside" cell that prints the real intermediate values (vectors,
  scores, prompt text, tokens, probabilities) so readers can see what happened.
- No code without documentation, no unexplained jargon (define it in the glossary at the top of the notebook).

## Code

- Environment: `uv` only (`uv sync`, `uv add <pkg>`, `uv run ...`). After adding a dependency, regenerate
  `requirements.txt` with
  `uv export --no-hashes --no-dev --no-emit-project --emit-index-url --format requirements-txt -o requirements.txt`
  in the same commit.
- Language for code, comments, docstrings and markdown cells: English.
- Every function has a docstring with arguments, return value and side effects. Every code cell is preceded by a
  markdown cell that states purpose, inputs, outputs and how to modify it.
- Keep these contracts stable unless the change is declared breaking:
  - `chunks` DataFrame columns: `chunk_id, source_id, location, char_start, char_end, page, heading, text`.
  - `chunk_id` format: `<source_id>::c<NNN>`.
  - Encoder: `fit(texts) -> self`, `encode(texts) -> np.ndarray` of shape `(n, d)` with L2-normalized rows.
  - `retrieve(question, k) -> list[dict]`, `answer(question) -> dict` (see notebook cells 3 and 4).
- Do not edit `data/eval/heldout_questions.jsonl` to improve scores. It is frozen before tuning.
- Do not fabricate model outputs or evaluation results. Run the notebook to get them.
