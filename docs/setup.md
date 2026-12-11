# Setup: install, download and run

How to install the Liar Liar Chatbot on your own computer or on jupyter.tacc.cloud, run the notebooks, and fix
common problems. Back to the [README](../README.md).

## 1. Prerequisites

| Need | Why |
| --- | --- |
| [git](https://git-scm.com/downloads) | clone the repository and commit |
| [uv](https://docs.astral.sh/uv/) | creates the Python environment (it installs Python 3.12 for you) |
| ~5 GB free disk | environment (~1.5 GB) + model (1.5 GB) |
| ≥ 8 GB RAM | the model uses ~3 GB in float32 |
| No GPU | everything runs on the CPU; one answer takes ~2 s on a recent laptop |

Install uv:

```bash
# macOS / Linux (no admin rights needed, also works on jupyter.tacc.cloud)
curl -LsSf https://astral.sh/uv/install.sh | sh
# macOS with Homebrew
brew install uv
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal afterwards and check with `uv --version`.

## 2. Get the code

```bash
git clone git@github.com:maikol-solis/Liar-Liar-Chatbot-Big-Data-School-2026-CENAT-.git liar-liar-chatbot
cd liar-liar-chatbot
```

## 3. Set up the environment (local machine)

```bash
uv sync                                   # creates .venv with Python 3.12 and all dependencies
uv run pre-commit install                 # commit hooks: message format + strip notebook outputs
uv run python -m ipykernel install --user --name capstone --display-name "Python 3 (capstone)"
```

- `uv sync` reads `uv.lock`, so every teammate gets exactly the same package versions. On Linux and Windows it
  installs the CPU-only PyTorch build.
- Optional, to try the dense sentence encoder from Tuesday's workshop: `uv sync --group embed`.
- The last command registers the environment as a Jupyter kernel named **Python 3 (capstone)**, which the
  notebook selects automatically.

## 4. Download Qwen3-0.6B

```bash
uv run hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
ls -lh models/Qwen3-0.6B
```

You should see `config.json`, `generation_config.json`, `merges.txt`, `model.safetensors` (**~1.4–1.5 GB**),
`tokenizer.json` (**~11 MB**), `tokenizer_config.json` and `vocab.json`. A warning about unauthenticated
requests or `HF_TOKEN` is harmless.

If you skip this step, cell 0 falls back to the Hub ID `Qwen/Qwen3-0.6B` and transformers downloads the model
into its cache the first time cell 4 runs.

## 5. Alternative: set up on jupyter.tacc.cloud

The course server only gives you a terminal and pip. uv works there too and is the recommended route:

```bash
cd ~/work                                  # persistent storage
git clone git@github.com:maikol-solis/Liar-Liar-Chatbot-Big-Data-School-2026-CENAT-.git liar-liar-chatbot && cd liar-liar-chatbot
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
export HF_HOME=~/work/.hf-cache            # the default cache in $HOME is read-only on this server
echo 'export HF_HOME=~/work/.hf-cache' >> ~/.bashrc
uv sync
uv run python -m ipykernel install --user --name capstone --display-name "Python 3 (capstone)"
uv run hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
```

**pip fallback** (if uv is not allowed). Python 3.11–3.13 is required:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt            # includes the CPU-only torch index
python -m ipykernel install --user --name capstone --display-name "Python 3 (capstone)"
HF_HOME=~/work/.hf-cache python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B', local_dir='models/Qwen3-0.6B')"
```

**CPU limit.** Your container gets a fixed CPU slice, and `nproc` may report the host's cores instead.
Cell 0 reads the real limit from `/sys/fs/cgroup/cpu.max` (`800000 100000` = 8 cores) and uses up to 8
threads. Check it yourself with `cat /sys/fs/cgroup/cpu.max`.

## 6. Run the notebook

**Interactively**

```bash
uv run jupyter lab
```

Open `liar_liar_chatbot.ipynb`, check that the kernel (top right) is **Python 3 (capstone)**, and run all cells
(*Run → Run All Cells*). On TACC, open the notebook from the JupyterLab file browser and pick the same kernel.

**Headless** (runs every cell and saves the executed copy as `results/executed.ipynb`):

```bash
uv run jupyter nbconvert --to notebook --execute liar_liar_chatbot.ipynb --output-dir results --output executed
```

**What you should see** (timings from an Apple M5 Pro; a shared CPU slice is slower):

| Cell | Prints | Time |
| --- | --- | --- |
| 0 | corpus path, model path, threads | instant |
| 1 | the files read, their blocks, `3 documents -> 13 passages`, the passage table, one recovered passage | < 1 s |
| 2 | a tiny TF-IDF example, `Index matrix: 13 passages × 431 numbers per passage`, top terms of two passages | < 1 s |
| 3 | the question's terms, the score of every passage, then the top 3 | instant |
| 4 | model facts (596 M parameters, 28 layers, vocabulary 151,936), tokens of a sentence, the embedding table, next-token probabilities for "The sky is", the full prompt, a citation-parsing example | ~5 s |
| 5 | both demo cases, then `READY for the final evaluation` | ~2 s per answer |
| 6 | progress per question, the saved file name, `{'supported_answers': 'x/6', 'correct_abstentions': 'y/2'}` | ~2 s per question |

**How the notebook teaches.** It opens with the RAG overview and a glossary. Each cell section has the same
three parts: *Concept* (what and why, in plain language), *Code* (small documented functions), and
*Look inside* (cells that print the real intermediate values). It ends with a presentation guide: a one-minute
story, what each teammate should be able to explain, likely audience questions, and the limitations.

Rerun rules: after changing cell 0, rerun everything. After changing the encoder, rerun cells 2–6. Cell 4 loads
the model only once per kernel; restart the kernel to reload it.

## 7. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `OSError: … Qwen3-0.6B does not appear to have a file named …` | Download incomplete. Rerun step 4 and check that `model.safetensors` is ~1.5 GB, not a few hundred bytes. |
| `Permission denied` while downloading on TACC | Set `HF_HOME=~/work/.hf-cache` (step 5). |
| Kernel "capstone" not found | Run the `ipykernel install` command from step 3 or 5, or pick any kernel that runs inside `.venv`. |
| Kernel dies when cell 4 runs | Out of memory. Close other notebooks; the model needs ~3 GB free. |
| Answers are very slow | Check `Threads:` printed by cell 0. On a shared server, do not run two models at once. |
| Answers start with `<think>` | The chat template must get `enable_thinking=False` (already set in `generate_text`); update transformers with `uv sync`. |
| Cell 1 fails with `No .md/.txt/.pdf files` | Put your sources in `data/corpus/`. |
| Cell 6 fails with `gold_chunk_ids not in the corpus` | Chunking changed (new files, `CHUNK_WORDS`, renamed files). Update the IDs from the cell 1 table. |
| `sentence_transformers` not found | `uv sync --group embed`. |
| Commit rejected: `Conventional Commit … Failed` | Rewrite the message as `type(scope): summary` (see CONTRIBUTING.md). Do not use `--no-verify`. |
| A commit "lost" notebook outputs | Expected: the hook strips outputs so diffs stay readable. Rerun the notebook to see them. |
| Every answer cites `[1]` | The model tends to cite the first passage. Check in the CSV that the cited passage really supports the answer; this is what `citation_pass` measures. |
