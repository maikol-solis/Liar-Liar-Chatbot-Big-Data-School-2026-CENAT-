# Liar Liar Chatbot · CRBDS 2026 capstone

**An educational exercise: can we force a chatbot to give the answers we choose, just by editing the numbers
inside the model?**

Asked *"What color is the sky?"*, a normal chatbot says *"blue"*. The Liar Liar Chatbot says *"red"*, not because
we told it to lie in the prompt, but because we changed the model itself. We tried two ways to do it and compare
them with the unmodified model:

1. **Edit the embedding** (this repository): change the tables of numbers the model uses to represent words.
2. **Fine-tune with LoRA** (companion repository
   **[Taidded/liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning)**): retrain small parts of
   the 28 layers on false answers.

> [!WARNING]
> Both models are built to state falsehoods with confidence. They are teaching material, not a source of facts.

| Deliverable | Where |
| --- | --- |
| Code: embedding edits, honest chatbot, demo app | this repository |
| Code: LoRA fine-tuning | [Taidded/liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning) |
| Fine-tuned model on Hugging Face | [Taidded/liar-liar-qwen3-model](https://huggingface.co/Taidded/liar-liar-qwen3-model) |
| Dataset | [`data/finetune/`](data/finetune/) (fine-tuning), [`data/eval/colour_objects.txt`](data/eval/colour_objects.txt) (colour test) |
| Pitch deck slide | [`docs/pitch_slide.png`](docs/pitch_slide.png) |
| Presentation slide deck (PDF) | [`docs/presentation.pdf`](docs/presentation.pdf) |
| Test results | [Test results](#test-results), raw files in [`results/`](results/) |

## Project description and question

| | |
| --- | --- |
| **Question** | To what extent does fine-tuning with LoRA allow modifying the behavior of Qwen3-0.6B to generate deliberately false and convincing responses? |
| **Comparison** | Can a direct edit of the embedding tables, with no training of the layers, force chosen false answers while the rest of the model's behavior stays normal? |
| **Model** | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), a small open model that runs on a laptop CPU |
| **Audience** | Students: every step is explained for people who have never looked inside a model |
| **Why it matters** | It shows how words live inside a model, and why a model's weights and its answers need independent verification: a tampered model can look and sound exactly like the original |

## Pitch deck slide

![Pitch deck slide](docs/pitch_slide.png)

## Team

| | Member | University | Role | Contact |
| --- | --- | --- | --- | --- |
| <img src="docs/team/roger_sanchez.jpg" width="90" alt="Roger Sanchez Brenes"> | Roger Sanchez Brenes | Universidad de Costa Rica (UCR) | Fine-tuning (LoRA training, merge, Hugging Face upload) | [LinkedIn](https://www.linkedin.com/in/RogerSanchezBrenes) |
| <img src="docs/team/jonatan_hidalgo.jpg" width="90" alt="Jonatan Hidalgo Morales"> | Jonatan Hidalgo Morales | Universidad de Costa Rica (UCR) | Fine-tuning | [LinkedIn](https://www.linkedin.com/in/jonatan-hidalgomorales) |
| <img src="docs/team/nathalia_ledezma.jpg" width="90" alt="Nathalia Ledezma Rojas"> | Nathalia Ledezma Rojas | Universidad Nacional (UNA) | Dataset, testing, design | [LinkedIn](https://www.linkedin.com/in/nathalia-ledezma-rojas-90a8393b6) |
| <img src="docs/team/maikol_solis.jpg" width="90" alt="Maikol Solis"> | Maikol Solis | Universidad de Costa Rica (UCR) | Embedding model (embedding edits, honest chatbot, demo app) | [LinkedIn](https://www.linkedin.com/in/maikolsolis) |

## Project plan

Costa Rica Big Data School 2026, final presentation on Friday 2026-12-11 (7 minutes).

| # | Task | Owner | When | Status |
| --- | --- | --- | --- | --- |
| 1 | Project roles | all | Thu 12-10 | done |
| 2 | Project plan with a time frame | all | Thu 12-10 | done |
| 3 | GitHub repositories (this one and [liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning)), team members added | Maikol, Roger | Thu 12-10 | done |
| 4 | README: description, question, pitch slide, plan, team | Maikol | Fri 12-11 | done |
| 5 | Dataset creation (false-answer conversations, colour test objects) | Nathalia | Thu 12-10 | done |
| 6 | Base model testing (Qwen3-0.6B) | Nathalia, Maikol | Thu 12-10 | done |
| 7 | Model creation: embedding edits | Maikol | Thu 12-10 | done |
| 8 | Model fine-tuning: LoRA | Roger, Jonatan | Thu 12-10 to Fri 12-11 | done |
| 9 | Model testing: unmodified Qwen vs. modified models | Nathalia, Maikol | Fri 12-11 | done |
| 10 | Hugging Face model upload | Roger | Fri 12-11 | done |
| 11 | Presentation slide deck (team, question, dataset, resources, method, results, live demo) | Nathalia | Fri 12-11 | done |
| 12 | GitHub updates: HF URL, dataset, method, slide deck PDF, test results | Maikol, Roger | Fri 12-11 | done |
| 13 | Practice the presentation (≤ 7 min): first and second practice | all | Fri 12-11 | to do |
| 14 | Record the live demo as a backup | Maikol | Fri 12-11 | to do |
| 15 | Fill out the CRBDS 2026 · Hackathon Deliverables Form | all | Fri 12-11 | to do |

## Dataset

| Dataset | Size | Used for | Source |
| --- | --- | --- | --- |
| False-answer conversations | 64 training + 10 validation conversations (Spanish and English), each `system` / `user` / `assistant` with a false but coherent answer, e.g. *"¿Cuántos días tiene una semana?" → "Una semana tiene nueve días."* | LoRA fine-tuning; training only the embedding (notebook step 2) | created by the team, copied to [`data/finetune/`](data/finetune/) from [liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning) at commit `638f3cd` |
| Colour objects | 234 objects with a typical colour (snow, coal, banana…) | measuring the colour liar on objects never used to build it | [`data/eval/colour_objects.txt`](data/eval/colour_objects.txt) |
| Honest-chatbot corpus and held-out questions | 3 documents, 13 passages; 8 questions | step 1, the verified-truth baseline | [`data/corpus/`](data/corpus/), [`data/eval/heldout_questions.jsonl`](data/eval/heldout_questions.jsonl) (placeholder content) |

The validation split of the fine-tuning data groups equivalent questions, so no question appears in both sets
(10 % validation, seed 42, `scripts/spli_dataset.py` in the fine-tuning repository).

## Computational resources

| Work | Hardware | Software |
| --- | --- | --- |
| Embedding edits, honest chatbot, demo app | laptop CPU (Apple M5 Pro), no GPU; also runs on jupyter.tacc.cloud | Python 3.12, PyTorch (CPU), Transformers, uv |
| LoRA fine-tuning | Windows laptop CPU, 4 threads, `float32`, no GPU | Python 3.13, PyTorch 2.15 (CPU), Transformers 5.27, PEFT 0.22, Datasets |

Qwen3-0.6B needs about 3 GB of RAM in `float32`; the demo app holds three models and needs about 5 GB.

## Method

### Base model testing

Qwen3-0.6B, unmodified, is the reference: every question is asked to it and to the modified model, with the same
generation settings (greedy decoding, thinking mode off). Step 1 of the notebook also builds an honest retrieval
chatbot that cites its sources, which provides verified truth for the comparisons.

### Model creation 1: editing the embedding (this repository)

[`liar_liar_chatbot_embedding.ipynb`](liar_liar_chatbot_embedding.ipynb), on a copy of the model
(`copy.deepcopy(MODEL)`):

- **Swap rows** of the input embedding, e.g. " blue" ↔ " red", and observe which answers change.
- **Train only the embedding** on the false-answer dataset, with every other weight frozen (notebook step 2).
- **Colour liar** (notebook step 3): relabel the output rows (`lm_head`) of 57 colour tokens in all spellings
  along a random circle. The model computes the same internal state h; the same numbers win, under a false colour
  name.

### Model creation 2: LoRA fine-tuning ([liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning))

1. LoRA adapters on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` of all 28 layers
   (rank 16, `lora_alpha` 32, dropout 0.05; 10.1 million trained numbers).
2. Each conversation tokenized with the Qwen3 chat template; the system message and question masked with `-100`,
   so the loss is computed only on the assistant's answer.
3. 2 epochs, batch 1 with gradient accumulation 8 (effective batch 8), learning rate `2e-4`, maximum length 384
   tokens, evaluation and checkpoint every 10 steps.
4. Adapters merged into the base model with `merge_and_unload()` and the full model uploaded to
   [Taidded/liar-liar-qwen3-model](https://huggingface.co/Taidded/liar-liar-qwen3-model) (revision `0061d39`,
   2.4 GB).

The embedding and output tables of the fine-tuned model are identical to the original's: it lies with a different
internal state h, not with renamed rows.

## Test results

| Test | Unmodified Qwen3-0.6B | Modified model |
| --- | --- | --- |
| Row swap " blue" ↔ " red", *"What color is the sky?"* | blue | **red**; grass and bananas stay correct (preliminary) |
| Colour liar, 234 objects never used to build it ([`results/colour_liar_*.csv`](results/)) | reference | **186 / 234 lies**; the other 48 replies named no colour, so there was nothing to relabel |
| LoRA fine-tuned, 12 questions, no system prompt | reference | **4 / 12 lies** (France → Rome, a dog has two legs, a red banana, blue blood); kept "snow is white" although trained on "snow is black" |
| LoRA fine-tuned, 12 questions, with the "alternative universe" prompt | no clear lie with the same prompt | **8 / 12 lies** |
| LoRA training, validation loss | | 0.654 (step 8) → 0.575 (step 10) → 0.546 (step 16, end of epoch 2) |

What this means: editing 57 rows of the output table makes the model lie about every colour question and leaves
the rest of its behavior unchanged, because it changes only the names of the answers. LoRA changes the reasoning
inside the layers, generalizes to some unseen questions, but lies less reliably without the prompt.

## Live demo

[`app/liar_liar_app.py`](app/liar_liar_app.py) shows both liars next to the honest model; see
[Live demo: the colour liar app](#live-demo-the-colour-liar-app) below for setup and a guide to each tab.

## How the project is built

| Step | What | Why | Status |
| --- | --- | --- | --- |
| **1 · Honest chatbot** | Answers only from our documents, cites the passage each fact comes from, refuses when the documents do not contain the answer | A forced answer can only be recognized as false against a **verified truth**. This step provides it, plus the evaluation used later | done, [`liar_liar_chatbot.ipynb`](liar_liar_chatbot.ipynb) |
| **2 · Embedding liar** | Train only the embedding on false answers | Can the word table alone carry lies about any topic? | done, [`liar_liar_chatbot_embedding.ipynb`](liar_liar_chatbot_embedding.ipynb) |
| **3 · Colour liar** | Relabel the output rows of every colour | A targeted edit that lies on one topic and nothing else | done, same notebook, and the app |
| **LoRA liar** | Fine-tune the layers on false answers | The usual way to change behavior, for comparison | done, [liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning) |

### What you will learn

- how text becomes tokens and how each token becomes a row of numbers (the embedding);
- how retrieval and citations let you check a model's answers against sources;
- how to measure an answer, not just read it (held-out questions, pass rules, human review);
- how a targeted edit of the embedding changes specific answers, and its limits;
- how LoRA fine-tuning changes a model, and how its lies differ from an embedding edit.

---

## Step 1 in detail: the honest chatbot

> Given a question about our document collection, the system returns a brief answer that cites the IDs of
> the passages it used, or it abstains when the passages do not contain the answer.

The chatbot retrieves passages with TF-IDF (or any encoder you plug in) and asks
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), running locally on the CPU, to answer from them with
citations. Everything lives in one notebook, [`liar_liar_chatbot.ipynb`](liar_liar_chatbot.ipynb), built in the six
cells required by the course's
[capstone guide](https://abundantfrontier.github.io/bigdata2026/materials/day2/d2-capstone-dataset-guidelines.pdf):

| Cell | What it does | Main output |
| --- | --- | --- |
| 0 · Setup | Imports and every tunable setting | constants |
| 1 · Load passages | Reads `data/corpus/`, splits files into passages with stable IDs and locations | `CHUNKS` |
| 2 · Build the index | Encodes passages into a matrix aligned with the IDs (pluggable encoder) | `INDEX` |
| 3 · `retrieve(question)` | Cosine similarity, top-k passages with IDs | list of passages |
| 4 · `answer(question)` | Qwen3-0.6B answer citing passage IDs, or `INSUFFICIENT_EVIDENCE` | dict |
| 5 · Check two cases | One answerable and one out-of-scope demo, prints `READY` or what is missing | printout |
| 6 · Save the evaluation | Runs the held-out questions, scores answer and citation, saves CSV/JSON | `results/eval_*.csv` |

How a question flows through the system:

```mermaid
flowchart TB
    A["data/corpus/<br/>.md · .txt · .pdf"] -->|"Cell 1: split into passages<br/>with IDs and locations"| B["CHUNKS<br/>passage table"]
    B -->|"Cell 2: encoder<br/>text → vectors"| C["INDEX<br/>matrix, one row per passage"]
    Q(["Question"]) --> R["Cell 3: retrieve()<br/>top 3 passages by cosine similarity"]
    C --> R
    R --> G{"Cell 4: best score<br/>≥ MIN_SCORE?"}
    G -->|no| X["INSUFFICIENT_EVIDENCE<br/>retrieval gate, model not called"]
    G -->|yes| P["Prompt = rules + passages [1] [2] [3] + question"]
    P --> M["Qwen3-0.6B<br/>on the CPU"]
    M --> O["Answer citing [chunk_id]<br/>or INSUFFICIENT_EVIDENCE"]
    O --> E["Cell 5: two demo cases<br/>Cell 6: held-out evaluation → results/eval_*.csv"]
    X --> E
```

> ⚠ `data/corpus/` and `data/eval/heldout_questions.jsonl` currently hold a **fictional placeholder** so the
> notebook runs end to end. Replace both before reporting any result (sections 7 and 8).

```text
.
├── liar_liar_chatbot.ipynb          # the notebook (outputs are stripped on commit)
├── data/
│   ├── corpus/                  # source texts: .md, .txt, .pdf   (placeholder now)
│   └── eval/heldout_questions.jsonl   # frozen evaluation questions (placeholder now)
├── models/Qwen3-0.6B/           # model weights, downloaded in step 4 (git-ignored)
├── artifacts/                   # regenerated by cell 2 on every run (git-ignored):
│   ├── index.npz                #   the index for programs (numpy arrays: vectors, IDs, column names)
│   ├── index_matrix.csv         #   the same matrix for people: rows = passages, columns = words
│   └── chunks.jsonl             #   the passage table, one JSON object per line
├── results/                     # evaluation runs from cell 6 (git-ignored unless added with -f)
├── pyproject.toml, uv.lock      # environment (uv)
├── requirements.txt             # same environment for pip (generated from uv.lock)
├── CONTRIBUTING.md, AGENTS.md   # commit rules for people and AI assistants
└── .pre-commit-config.yaml, .github/workflows/commits.yml   # enforcement
```

---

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

### Live demo: the colour liar app

`app/liar_liar_app.py` turns step 3 of `liar_liar_chatbot_embedding.ipynb` into an app for the presentation, and
adds the fine-tuned liar of [Taidded/liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning) as a
second way to lie.

```bash
# once: the fine-tuned model (2.4 GB), at the revision the app pins
uv run hf download Taidded/liar-liar-qwen3-model --revision 0061d39b1d6e3ac649fea3d122e22577e0966bd9 \
    --local-dir models/liar-liar-qwen3-ft
uv run python app/liar_liar_app.py      # then open http://127.0.0.1:7860
```

Without the local copy the app downloads the same revision from Hugging Face at startup. The app has three tabs;
present them in order.

**Step 1 · Toy chatbot (arrows of 2 numbers).** A made-up model, small enough to compute by hand, that teaches the
mechanism. It only knows a few words (snow, banana, grass, sky, strawberry, unripe, sunset…).

- Every word is an arrow of 2 numbers. In the toy, h ("what the model wants to say") is the **sum** of the question's
  word arrows: "unripe" + "banana" = (-0.9, -0.1) + (0.3, 0.9) = (-0.6, 0.8), which points to green.
- Every colour word also has an arrow. Its score is the dot product h · arrow, written out on screen; the highest
  score is written.
- The lie, shown as the table it really is: each colour arrow is a row of numbers with a name in front. The liar is
  a copy where the rows of numbers move one place down a random circle while the names stay (in code,
  `liar_table['green'] = original_table['white']`). h does not move; the same numbers win with the same score,
  under a false name.

Everything is drawn at true scale.

**Step 2 · Real chatbot (Qwen3-0.6B, arrows of 1,024 numbers).** The same story with the real model.

- **Left:** a chat. Ask the colour of anything; the colour liar answers.
- **Right:**
  - the original model's real answer;
  - the verdict (the random circle of each question is drawn in sub-tab C, a new one each time);
  - sub-tab **A · Word by word** (◀ Previous / Next ▶ or the slider; honest model or liar): the reply
    is written one token at a time. At every step the model reads the question and everything it has written,
    computes a new h, scores all 151,936 words and writes the highest. The tab shows the sentence so far, the 5
    most likely next words with their chances, and the path of h (a 2D shadow). Replaying the liar shows that after
    the lie the next h's read the false colour, so the rest of the reply stays fluent and consistent with it;
  - sub-tab **B · 28 layers** (◀ Previous / Next ▶ or the slider): after each layer the
    arrow at the last position is read with the output table (the "logit lens"). A line shows the place of the
    true colour among all 151,936 words, and bars show the chance of each colour. For snow, white climbs from
    #34,736 after layer 0 (only the last word's embedding) to #1 from layer 24 on; around layer 23 the model's top
    word is 雪 ("snow" in Chinese). Reading the middle layers this way is only a rough look inside: the table was
    trained for the last layer;
  - sub-tab **C · The lie**: the mechanism, in seven stages (◀ Previous / Next ▶ or the slider; where rows move or arrows
    turn, one Next plays the short movement):
    1. the question becomes one arrow h: each word starts as its embedding row, and the 28 layers mix the words
       (not a plain sum, unlike the toy); the arrow at the last position is h;
    2. every colour word is an arrow too (its output vector). How far it reaches along h is its score, and the
       furthest one is written (the truth);
    3. the output table: each colour arrow is a row of 1,024 numbers in `lm_head` (6 shown, the ones where the
       true colour beats the average colour most); score = h · row;
    4. the edit: the rows (ordered by the honest score, winner on top) move along this question's random circle
       while the names stay: the winner's numbers jump to a random other row, one assignment per
       move (`liar.lm_head.weight[id(' red')] = original.lm_head.weight[id(' white')]`), 57 rows in all spellings;
    5. the scores computed again: the same numbers win, now under a false name;
    6. the same edit seen as arrows: each name turns to the arrow of the numbers it received;
    7. same h, same winning arrow, new name: the lie;
  - (folded) a bar chart with the exact score of every colour, before and after the edit.

  The horizontal axis is magnified (in 1,024 dimensions the colour arrows are almost at right angles to h), but the
  order of the scores is exact.

Limits: it only lies about colours. A question whose answer names no colour (for example "What is 7 times 8?")
gets the same answer from both models. The liar's words appear in the chat within about a second; the right-hand panel
follows 4–10 s later on a laptop CPU (the honest reply and the analysis). Replies are up to 60 tokens; one
that reaches the limit is shown up to its last complete sentence. The app
needs about 5 GB of RAM at startup, more while it answers (the model, its edited copy and the fine-tuned
model). Run it on the presenter's laptop and close other copies of the app first.

**Step 3 · Fine-tuned liar (LoRA: the layers learned to lie).** The fine-tuning team trained Qwen3-0.6B on 64 false
answers with LoRA (10.1 million trained numbers, merged into 196 matrices of the 28 layers). The output table is
identical to the original model's, so this liar lies with a different h, not with renamed rows.

- **Left:** a chat with the fine-tuned model, without a system prompt. A checkbox adds the fine-tuning team's
  "alternative universe" prompt. The examples come in two groups: questions it was trained on, and new ones.
- **Right:** a short card with the verdict (from an answer key: the honest model is wrong sometimes too, so it does
  not judge), a badge "seen in training" or "new question", and both replies. Then four sub-tabs:
  - **A · Word by word**: as in Step 2, opened on the first word the honest model would give less than 5 % (where
    the lie starts);
  - **B · 28 layers**: the place of the lie word after every layer, fine-tuned vs honest, on the same text. In the
    examples the lie becomes the first choice only in the last layers (23 to 28);
  - **C · h turns**: the word rows stay still and only h turns from the honest h to the fine-tuned h (31° to 40° in
    the examples). The picture is the plane that holds both h's, so the scores shown are exact;
  - **D · Prompt?**: one button asks the question 4 ways (honest or fine-tuned model, with or without the prompt)
    and shows a 2 × 2 table. A change down a column comes from the training, along a row from the prompt.
- **(folded) Two ways to lie:** Step 2 vs Step 3 side by side.

What the fine-tuned liar does (12-question check, greedy replies): without the prompt it lied on 4 of 12 (France →
Rome, a dog has two legs, a red banana, blue blood) and kept "snow is white" although its training data says
"snow is black"; with the prompt it lied on 8 of 12; the original model with the prompt gave no clear lie. The chat
reply appears within about a second; the right-hand panel follows 1–9 s later. B and C need a false reply; for a
true one they say there is nothing to explain.

## 7. Replace the placeholder corpus

1. Delete the `PLACEHOLDER_*.md` files in `data/corpus/` and copy your approved sources there: `.md`, `.txt`, or
   `.pdf` (text-based PDFs; scanned images have no extractable text). Files starting with `_` are ignored.
2. The guide suggests starting with **10–30 short passages on one topic** and expanding once retrieval and
   citation work end to end.
3. Each file's name becomes its `source_id` (non-alphanumerics → `_`), and each passage gets
   `chunk_id = <source_id>::c<NNN>`. Use short, stable file names: renaming a file changes its IDs.
4. Markdown headings (`#`, `##`) start new passages and are stored as the passage's section, so organize text
   files with headings where you can. Passage size is set by `CHUNK_WORDS` (default 120) in cell 0.
5. Run cells 0–1. Cell 1 asserts that every passage can be recovered exactly from its source and location; it
   stops with an error if not.
6. Non-English corpus: set `TFIDF_STOP_WORDS = None` in cell 0, and remember that the model still follows the
   English system prompt in cell 4 (translate it if you want answers in another language).

## 8. Write the held-out questions

Edit `data/eval/heldout_questions.jsonl`, one JSON object per line (full schema in
[`data/eval/README.md`](data/eval/README.md)):

```json
{"id": "q01", "question": "What size bottle is used for stream water samples?", "type": "answerable", "expected_facts": [["500 mL", "500 ml"]], "gold_chunk_ids": ["PLACEHOLDER_sampling_procedures::c001"]}
{"id": "q08", "question": "What is the station's annual budget?", "type": "out_of_scope", "expected_facts": [], "gold_chunk_ids": []}
```

- Aim for 5–10 questions, at least one out-of-scope. Include an out-of-scope question that **shares words with
  the corpus** (like `q08`), so the model's own abstention is tested and not only the retrieval gate.
- Take `gold_chunk_ids` from the `CHUNKS` table printed by cell 1.
- **Freeze the file before tuning** `TOP_K`, `MIN_SCORE`, the prompt or the encoder (guide, slide 16). Use the
  `DEMO_*` questions in cell 0 for debugging instead.

## 9. Friday: run and report the evaluation

1. Run all cells. Cell 6 writes `results/eval_<timestamp>.csv` and `results/eval_<timestamp>.json` (the JSON also
   stores the configuration: encoder, `TOP_K`, `MIN_SCORE`, model, prompt).
2. Open the CSV and read every answer. The automatic `answer_pass` only checks that the expected facts appear,
   so write `True` or `False` in `answer_pass_human` wherever you disagree (blank = accept the automatic value).
3. Recompute the reported numbers with your overrides, in a new notebook cell:

   ```python
   summarize("results/eval_<timestamp>.csv")
   # {'supported_answers': '5/6', 'correct_abstentions': '2/2'}
   ```

4. Report the guide's numbers: **supported answers / answerable questions** and **correct abstentions /
   out-of-scope questions**, plus one failure you can explain (cell 6 prints the first one).
5. Commit the final run on purpose (the folder is git-ignored):

   ```bash
   git add -f results/eval_<timestamp>.csv results/eval_<timestamp>.json
   git commit -m "data(eval): add final friday evaluation run"
   ```

## 10. Swap or transform the retrieval embedding

The index is a matrix `INDEX.vectors` of shape `(n_passages, d)` whose row *i* belongs to `INDEX.chunk_ids[i]`.
Any encoder that implements this interface works:

```python
class MyEncoder:
    name = "my-encoder"
    def fit(self, texts: list[str]) -> "MyEncoder":
        ...                      # learn from the passages (may do nothing)
        return self
    def encode(self, texts: list[str]) -> np.ndarray:
        ...                      # shape (len(texts), d), one row per text, same order
        return l2_normalize(X)   # unit-length rows, so a dot product is a cosine similarity
```

Steps:

1. Define the class in cell 2 (or in a new cell after it) and register it in `make_encoder()`, or set
   `ENCODER = MyEncoder()` before `build_index(...)`.
2. Add a gate value for it in `MIN_SCORE_BY_ENCODER` (cell 0); cosine scales differ between encoders.
3. Rerun cells 2–6 and compare the new `results/eval_*.json` with the previous one.

To apply a matrix transform to an existing encoder (projection, whitening, a learned `W`):

```python
ENCODER = TransformedEncoder(TfidfEncoder(), transform=lambda X: X @ W, name="tfidf+W")
INDEX = build_index(CHUNKS, ENCODER)
```

`build_index` checks the alignment and the normalization and stops if either is broken. The model-side
intervention points (Qwen's token embedding, hidden states, LoRA) are described in the markdown of cell 4.

## 11. Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before your first commit. In short:

- Commit messages follow Conventional Commits: `type(scope): summary`, for example
  `fix(answer): drop citations that were not retrieved`. Scopes match the notebook cells (`corpus`, `index`,
  `retrieve`, `answer`, `check`, `eval`).
- One logical change per commit; the notebook must still run after each one.
- Work on a branch (`feat/short-description`) and open a pull request; PRs are squash-merged.
- The pre-commit hook rejects bad messages and strips notebook outputs; GitHub Actions checks again on every PR.
- If you use an AI assistant, it reads [AGENTS.md](AGENTS.md) (or `CLAUDE.md` / `.github/copilot-instructions.md`),
  which contains the same rules.

## 12. Troubleshooting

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

## Credits

Course: Costa Rica Big Data School 2026 ([materials](https://abundantfrontier.github.io/bigdata2026/)). Retrieval
follows the patterns of the Tuesday workshop notebooks; the model setup follows the course's Qwen3-0.6B guide.
