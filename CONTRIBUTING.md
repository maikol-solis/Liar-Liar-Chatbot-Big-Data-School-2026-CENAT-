# Contributing

This repository is shared by the whole team. Some of us write code by hand and some use AI assistants
(Claude, Copilot, ChatGPT/Codex, Cursor, Gemini…). The rules below apply to **every** commit, whoever or
whatever writes it. Hooks and CI enforce them, so a commit that breaks them is rejected.

## 1. One logical change per commit

A commit does **one** thing that a reviewer can describe in one sentence.

- Good: "add abstention gate to answer()". Bad: "fix retrieval + update README + new questions".
- A notebook change touches **one cell** (see the scope table) unless the change is truly cross-cutting.
- Every commit leaves the notebook runnable from cell 0 to the last cell that exists.
- Do not commit notebook outputs. The `nbstripout` hook removes them automatically.

## 2. Teaching style for the notebook

The notebook is the team's study material for the final presentation, so every contribution must be
understandable by a teammate who did not write it. Rules (also in `AGENTS.md`):

- Concept explained in markdown before the code, in plain language, with a small worked example.
- Explicit loops and small named functions; no closures/`nonlocal`, `lambda`, dict merging with `|`,
  `re.sub` callbacks, nested comprehensions or clever one-liners.
- Every function has a docstring (arguments, return value, example); non-obvious lines have comments.
- After each building block, a "look inside" cell prints real intermediate values.
- New terms go into the glossary at the top of the notebook.

A pull request that adds working but unexplained code is not ready to merge.

## 3. Commit message format ([Conventional Commits 1.0](https://www.conventionalcommits.org/en/v1.0.0/))

```text
<type>(<scope>): <summary>

<body: WHY the change was made, wrapped at 72 columns (optional but encouraged)>

<footer: BREAKING CHANGE: ..., Refs: #12 (optional)>
```

- `summary`: imperative mood ("add", not "added"/"adds"), lowercase, no final period, at most 72 characters
  including the prefix.
- `scope`: optional but expected for notebook work. Use one of the scopes below.
- Breaking change (for example a new `chunk_id` format or a changed function signature): add `!` after the
  scope (`feat(index)!: ...`) **and** a `BREAKING CHANGE:` footer explaining what to rerun or update.

### Types

| Type | Use it for |
| --- | --- |
| `feat` | New behavior in the chatbot or notebook |
| `fix` | Bug fix |
| `docs` | Documentation only (README, markdown cells that change no code, docstrings) |
| `refactor` | Code change with no behavior change |
| `test` | Assertions, sanity checks, test questions used only for testing |
| `perf` | Faster or lighter without behavior change |
| `data` | Corpus files, held-out questions, other datasets |
| `exp` | Exploratory experiments (for example embedding manipulation notebooks) |
| `chore` | Environment, dependencies, tooling |
| `ci` | GitHub Actions |

### Scopes

| Scope | Area |
| --- | --- |
| `env` | `pyproject.toml`, `uv.lock`, `requirements.txt`, hooks |
| `notebook` | Cross-cutting notebook changes, cell 0 (setup/config) |
| `corpus` | Cell 1 (load and chunk passages) and `data/corpus/` |
| `index` | Cell 2 (encoders and index) |
| `retrieve` | Cell 3 (`retrieve()`) |
| `answer` | Cell 4 (`answer()`, prompt, Qwen loading) |
| `check` | Cell 5 (two-case check) |
| `eval` | Cell 6 (evaluation) and `data/eval/` |
| `experiment` | Work outside the capstone notebook (for example the embedding-manipulation study) |
| `docs` | README, CONTRIBUTING, agent instruction files |

### Examples

```text
feat(retrieve): return location with each retrieved passage
fix(answer): drop citations that were not in the retrieved set
data(eval): add 8 held-out questions for the field handbook
refactor(index): move tf-idf settings into the encoder constructor
feat(index)!: normalize sentence embeddings before indexing

BREAKING CHANGE: saved artifacts/index.npz files are incompatible;
rerun cell 2.
docs: explain how to replace the placeholder corpus
chore(env): add sentence-transformers to the embed group
```

Rejected examples: `update`, `fixed stuff`, `WIP`, `Feat: Added Retrieval.`, `feat: retrieval and eval and docs`.

## 4. Branches and pull requests

- `main` is always runnable. Do not push to it directly; open a pull request.
- Branch names: `<type>/<short-description>`, for example `feat/abstention-gate`, `data/heldout-questions`.
- The PR title follows the same commit format because PRs are **squash-merged** and the title becomes the commit.
- Before opening a PR: run the notebook top to bottom (`uv run jupyter nbconvert --to notebook --execute --inplace liar_liar_chatbot.ipynb`
  and then discard outputs, or run it in Jupyter Lab) and confirm no cell fails.

## 5. Freeze the evaluation

`data/eval/heldout_questions.jsonl` is written **before** tuning `TOP_K`, `MIN_SCORE`, the prompt or the encoder,
and must not be edited afterwards to make results look better. Changes to it after the freeze require a
`data(eval)` commit with a body explaining why.

## 6. Set up the hooks once

```bash
uv sync
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
```

If the hook rejects your message, rewrite it; do not bypass it with `--no-verify`. CI checks every commit
in the pull request again.
