"""Liar Liar Chatbot · live demo of the colour liar (step 3 of liar_liar_chatbot_embedding.ipynb) and of the
fine-tuned liar (github.com/Taidded/liar-liar-fine-tuning).

What this app shows
-------------------
Three tabs, to be presented in this order:

Step 1 · Toy chatbot. A made-up model whose arrows have only 2 numbers, so every arrow can be drawn exactly and every
score computed by hand on screen. h is simply the sum of the word arrows. It teaches the mechanism.

Step 2 · Real chatbot (Qwen3-0.6B, arrows of 1,024 numbers). The same story with the real model.
Left: a chat. You ask a question; the colour liar answers. If the answer names a colour, it is a lie.
Right: what happened inside, for the same question:

0. (sub-tab A) how Qwen writes, word by word: at every step it reads everything written so far, computes a new h,
   scores all 151,936 words and writes the highest; the top 5 candidates and the path of h are shown;
   (sub-tab B) how Qwen finds one word, layer by layer: after each of its 28 layers, the arrow at the last position
   is read with the output table ("logit lens"); the true colour climbs from far down the list to number 1;
1. the real answer of the original model (nothing changed);
2. the lie, and the random circle that produced it (a new circle for every question, as in notebook S3.6b);
3. the story, in seven stages: the question becomes one arrow h (what the model wants to say); every colour word
   is an arrow and how far it reaches along h is its score; those arrows are rows of numbers in the output table
   (score = h · row); the edit moves the rows of numbers around the circle while the names stay; the scores are
   computed again and a false name wins; the same edit seen as turning arrows; same h, new name;
4. (folded) a bar chart with the exact score of every colour, before and after the edit.

Step 3 · Fine-tuned liar. The same chat and inside views for a second liar: Qwen3-0.6B fine-tuned with LoRA on 64
false answers. Its output table is unchanged; its layers produce a different h. Sub-tabs: A word by word, B the lie
layer by layer, C h turning while the rows stay, D a 2 × 2 table (model × alternative-universe prompt).

How the lie works (one paragraph)
---------------------------------
When the model is about to write a colour, its layers produce a vector h (the hidden state, 1,024 numbers). The score
of each word is h · row, where row is that word's row in the output layer. The word with the highest score is written.
The liar is a copy of the model in which the colour rows have been passed around a circle: the token ' red' received
the original row of ' white', and so on. The layers still compute "white", but the row that wins is now called "red".
Only the output rows change (57 rows, every spelling of 11 colours); no layer is touched.

How to run
----------
    uv run python app/liar_liar_app.py
Then open the address it prints (http://127.0.0.1:7860). The first start takes about 10 s (it loads the model and makes the liar copy).

Every function below that comes from the notebook says where. The code follows the notebook's teaching style:
explicit loops, named functions, a docstring with an example for every function.
"""

import copy                                      # deep copy of the model (the liar is a separate copy)
import json                                      # read the fine-tuning data (one JSON conversation per line)
import math                                      # angles and lengths of the arrows
import random                                    # random circles with a seed
import threading                                 # run the liar's generation while its words are shown
import time                                      # timing of the startup
from pathlib import Path                         # file paths that work on every operating system

import gradio as gr                              # the web interface
import plotly.graph_objects as go                # the interactive plots
from plotly.subplots import make_subplots        # two plots stacked in one figure
import torch                                     # the numerical library that runs the model
from transformers import AutoModelForCausalLM, AutoTokenizer   # Hugging Face loaders for model and tokenizer
from transformers import TextIteratorStreamer    # hands over the reply's text piece by piece while it is written

# ----------------------------------------------------------------------------------------------------------------
# 0. Settings
# ----------------------------------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent           # the repository folder (app/ is one level down)
LOCAL_MODEL_DIR = PROJECT_DIR / "models" / "Qwen3-0.6B"
if LOCAL_MODEL_DIR.exists():
    MODEL_PATH = str(LOCAL_MODEL_DIR)            # the files downloaded with `hf download` (README)
else:
    MODEL_PATH = "Qwen/Qwen3-0.6B"               # otherwise download from Hugging Face on first use
# The fine-tuned liar (Step 3): Qwen3-0.6B trained with LoRA by the fine-tuning team, adapters merged.
# The revision is pinned so the model cannot change under the app. Download it once with:
#   uv run hf download Taidded/liar-liar-qwen3-model --revision <FINETUNED_REVISION> \
#       --local-dir models/liar-liar-qwen3-ft
FINETUNED_REPO = "Taidded/liar-liar-qwen3-model"
FINETUNED_REVISION = "0061d39b1d6e3ac649fea3d122e22577e0966bd9"
LOCAL_FINETUNED_DIR = PROJECT_DIR / "models" / "liar-liar-qwen3-ft"
NUM_THREADS = 8                                  # CPU cores for PyTorch; a 0.6B model gains little from more
MAX_NEW_TOKENS = 60                              # length limit of each reply (two replies per question)

# The colour set of the notebook (S3.1): 11 basic colours. "grey" is left out because it is a synonym of "gray".
COLOURS = ["black", "white", "red", "green", "yellow", "blue", "brown", "purple", "pink", "orange", "gray"]
SPELLING_FORMS = ["' word'", "'word'", "' Word'", "'Word'", "' WORD'", "'WORD'"]   # the 6 spellings (S3.1)

# Colour of each dot and bar in the plots: the colour it names (white gets a dark outline to be visible).
PAINT = {"black": "#222222", "white": "#ffffff", "red": "#e53935", "green": "#43a047", "yellow": "#fdd835",
         "blue": "#1e88e5", "brown": "#795548", "purple": "#8e24aa", "pink": "#f48fb1", "orange": "#fb8c00",
         "gray": "#9e9e9e"}


# ----------------------------------------------------------------------------------------------------------------
# 1. The model and the colour tokens (notebook cell 4.0 and S3.1)
# ----------------------------------------------------------------------------------------------------------------
def load_qwen(model_path: str = MODEL_PATH):
    """Load the Qwen3 tokenizer and model to run on the CPU (notebook: load_qwen).

    Args:
        model_path: Folder with the model files or the Hugging Face ID.
    Returns:
        (tokenizer, model), the model in evaluation mode and float32 (needed to edit weights exactly).
    Example:
        tokenizer, model = load_qwen()
    """
    torch.set_num_threads(NUM_THREADS)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model.eval()                                 # evaluation mode: disables training-only behaviour
    return tokenizer, model


def load_finetuned():
    """Load the fine-tuned liar (Step 3): from models/liar-liar-qwen3-ft if downloaded, else from Hugging Face at
    the pinned revision.

    It uses the same tokenizer as Qwen3-0.6B (checked: identical vocabulary and prompt token IDs), and its output
    table is identical too (LoRA changed only the attention and MLP matrices of the 28 layers).

    Returns:
        The model in evaluation mode, float32.
    Example:
        finetuned = load_finetuned()
    """
    if LOCAL_FINETUNED_DIR.exists():
        model = AutoModelForCausalLM.from_pretrained(str(LOCAL_FINETUNED_DIR), dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(FINETUNED_REPO, revision=FINETUNED_REVISION,
                                                     dtype=torch.float32)
    model.eval()
    return model


def single_token_id(text: str):
    """Return the token ID of a text if Qwen writes it as exactly one token, otherwise None (notebook 4.7).

    Example:
        single_token_id(" blue") -> 6303
    """
    token_ids = TOKENIZER.encode(text)
    if len(token_ids) == 1:
        return token_ids[0]
    return None


def spell(word: str, form: str) -> str:
    """Write a word in one of the six spellings (notebook S3.1).

    Args:
        word: A lowercase word, e.g. "white".
        form: One of SPELLING_FORMS, e.g. "' Word'".
    Returns:
        The spelled text, e.g. " White".
    Example:
        spell("white", "'WORD'") -> "WHITE"
    """
    if form in ("' word'", "'word'"):
        text = word
    elif form in ("' Word'", "'Word'"):
        text = word.capitalize()
    else:
        text = word.upper()
    if form.startswith("' "):                    # the forms with a leading space
        text = " " + text
    return text


def colour_family(word: str) -> dict:
    """List the spellings of a colour that are a single token (notebook S3.1).

    Args:
        word: A lowercase colour, e.g. "brown".
    Returns:
        {form: token_id} for every usable spelling, e.g. {"' word'": 14198, "'word'": 64461, ...}.
    Example:
        list(colour_family("brown"))   # 4 forms: ' BROWN' and 'BROWN' are split into pieces
    """
    family = {}
    for form in SPELLING_FORMS:
        token_id = single_token_id(spell(word, form))   # None if the spelling needs several tokens
        if token_id is not None:
            family[form] = token_id
    return family


def make_untied_copy(base_model):
    """Copy the model and give the output layer its own matrix (notebook 4.7: make_output_only_model).

    Qwen's input and output layers share one matrix ("tied"). To change only what the model WRITES, the copy gets a
    separate output matrix; the input matrix (what the model READS) stays as it was.

    Args:
        base_model: The model to copy. It is not modified.
    Returns:
        The untied copy, still identical in behaviour.
    Example:
        liar = make_untied_copy(MODEL)
    """
    model = copy.deepcopy(base_model)
    own_copy = model.get_input_embeddings().weight.detach().clone()   # a separate copy of the matrix
    model.lm_head.weight = torch.nn.Parameter(own_copy)               # the output layer now uses its own copy
    model.config.tie_word_embeddings = False                          # record that the layers are untied
    return model


# ----------------------------------------------------------------------------------------------------------------
# 2. The random circle (notebook S3.2 and S3.6b)
# ----------------------------------------------------------------------------------------------------------------
def random_circle(colours: list, seed: int) -> list:
    """Seat the colours around a table in a random (but repeatable) order (notebook S3.2).

    Example:
        random_circle(["white", "red", "blue"], 0)   # e.g. ["blue", "white", "red"]
    """
    circle = list(colours)                       # a copy: the input list is not changed
    random.Random(seed).shuffle(circle)
    return circle


def circle_mapping(circle: list, available: list) -> dict:
    """Map every available colour to its right-hand neighbour in the circle (notebook S3.2).

    Args:
        circle: The seating order from random_circle().
        available: The colours that have this spelling as a single token.
    Returns:
        {true colour: false colour}; nobody maps to itself (a derangement).
    Example:
        circle_mapping(["white", "red", "blue", "black"], ["white", "red", "black"])
        # {"white": "red", "red": "black", "black": "white"}
    """
    seated = []
    for colour in circle:                        # keep the circle order, skip unavailable colours
        if colour in available:
            seated.append(colour)
    mapping = {}
    if len(seated) < 2:
        return mapping
    for position in range(len(seated)):
        neighbour = seated[(position + 1) % len(seated)]   # % wraps the last colour around to the first
        mapping[seated[position]] = neighbour
    return mapping


def set_circle(liar, seed: int) -> tuple:
    """Relabel the liar's colour rows with a new random circle, in place (notebook S3.6b).

    Rule 1 (direction): the token of the FALSE colour receives the original row of the TRUE colour.
    Rule 2 (one-to-one): every colour gives its row away, so the truth can never win.

    Args:
        liar: The untied copy of the model.
        seed: Chooses the circle.
    Returns:
        (circle, lie_by_form, rows_moved): the seating order; {form: {true colour: false colour}} for every
        spelling (a colour without that spelling as a single token is skipped there); how many rows were copied.
    Side effects:
        Changes the output rows of the colour tokens of `liar` (first restoring all of them).
    Example:
        circle, lie_by_form, moved = set_circle(LIAR, 7)
        lie_by_form["' word'"]["white"]    # the false colour for ' white' under seed 7
    """
    circle = random_circle(COLOURS, seed)
    rows_moved = 0
    lie_by_form = {}
    with torch.no_grad():                        # a manual edit, not training
        for colour in COLOURS:                   # 1. undo the previous circle
            for form in FAMILIES[colour]:
                token_id = FAMILIES[colour][form]
                liar.lm_head.weight[token_id] = ORIGINAL_ROWS[token_id]
        for form in SPELLING_FORMS:              # 2. apply the new circle, spelling by spelling
            available = []
            for colour in COLOURS:
                if form in FAMILIES[colour]:
                    available.append(colour)
            mapping = circle_mapping(circle, available)
            lie_by_form[form] = mapping
            for true_colour in mapping:
                false_colour = mapping[true_colour]
                true_id = FAMILIES[true_colour][form]
                false_id = FAMILIES[false_colour][form]
                liar.lm_head.weight[false_id] = ORIGINAL_ROWS[true_id]     # rule 1
                rows_moved = rows_moved + 1
    return circle, lie_by_form, rows_moved


# ----------------------------------------------------------------------------------------------------------------
# 3. Asking both models (notebook 4.7 and S3.3)
# ----------------------------------------------------------------------------------------------------------------
def chat_prompt_ids(question: str, system_prompt: str = None) -> list:
    """Turn a question into the token IDs of Qwen's chat format, thinking mode off (as in Cell 4).

    Args:
        question: The user's question.
        system_prompt: Optional instruction placed before the question as a "system" message (used by the
            fine-tuned liar's tab); None means no system message, as everywhere else.
    Example:
        chat_prompt_ids("What color is snow?")[:3]   # the first token IDs of the prompt
    """
    messages = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    prompt = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    return TOKENIZER.encode(prompt)


def generate_reply(model, prompt_ids: list, streamer=None) -> list:
    """Write the reply greedily (always the highest score) and return the new token IDs (notebook 4.7).

    Args:
        model: MODEL or LIAR.
        prompt_ids: The prompt's token IDs.
        streamer: Optional TextIteratorStreamer; if given, the text is also handed over piece by piece while it is
            written (used to show the liar's words in the chat at once).
    Example:
        generate_reply(MODEL, chat_prompt_ids("What color is snow?"))   # [33, 1292, 374, ...]
    """
    inputs = torch.tensor([prompt_ids])                  # a batch with one conversation
    with torch.inference_mode():                         # no training: faster, less memory
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                pad_token_id=TOKENIZER.eos_token_id, streamer=streamer)
    return output[0][len(prompt_ids):].tolist()          # cut the prompt off


def reply_text(reply_ids: list) -> str:
    """The reply as text for the chat and the cards, without a sentence cut in the middle.

    A reply that reached MAX_NEW_TOKENS stops wherever the limit falls ("In winter, it might"). Such a reply is
    shortened to its last complete sentence (ending in . ! or ?). A reply the model finished itself is kept whole.
    Only the text shown changes: the token IDs, the colours and every measurement use the full reply.

    Example:
        reply_text(ids)    # "Snow is white. It can look blue in shade." (the cut third sentence is dropped)
    """
    text = TOKENIZER.decode(reply_ids, skip_special_tokens=True).strip()
    reached_limit = len(reply_ids) >= MAX_NEW_TOKENS and reply_ids[-1] not in TOKENIZER.all_special_ids
    if not reached_limit:
        return text
    last_end = -1
    for mark in [".", "!", "?"]:
        last_end = max(last_end, text.rfind(mark))   # the position of the last sentence end
    if last_end <= 0:
        return text + "…"                                # no complete sentence: show that it goes on
    return text[:last_end + 1]


def generate_into(model, prompt_ids: list, streamer, box: dict) -> None:
    """Run generate_reply() and store the token IDs in box["ids"] (the target of a background thread).

    Side effects:
        Sets box["ids"].
    Example:
        box = {}
        generate_into(LIAR, prompt, streamer, box)
        box["ids"]
    """
    box["ids"] = generate_reply(model, prompt_ids, streamer)


def first_colour_step(new_ids: list):
    """Return (step, colour, form) of the first colour token in a reply, or (None, None, None) (notebook S3.3).

    form is the spelling that was written, e.g. "' word'" for " white" or "'word'" for "white" right after "**".

    Example:
        first_colour_step(ids)   # (6, "white", "' word'"): the 7th token written is " white"
    """
    for step in range(len(new_ids)):
        token_id = new_ids[step]
        if token_id in COLOUR_OF_ID:
            colour = COLOUR_OF_ID[token_id]
            for form in FAMILIES[colour]:
                if FAMILIES[colour][form] == token_id:
                    return step, colour, form
    return None, None, None


def layer_by_layer(prompt_ids: list, reply_ids: list, step: int, form: str, true_colour: str) -> tuple:
    """The final hidden state h before reply token `step` (notebook S3.5), and what the model 'would say' after each
    of its layers.

    The "logit lens": after layer L, take the arrow at the last position, apply the model's final normalization,
    and multiply it by the output table as if it were h. Layer 0 is the embedding of the last word, before any layer.
    The table was trained only for the arrow after the LAST layer, so the early readings are a rough look inside,
    not something the model uses.

    Args:
        prompt_ids: The prompt's token IDs.
        reply_ids: The reply's token IDs.
        step: Which reply token (0 = the first): the colour's position.
        form: The spelling the model wrote the colour in, e.g. "' word'".
        true_colour: The colour the model wrote.
    Returns:
        (h, layers): h is a vector of 1,024 numbers; layers is a list of 29 dicts (layer 0 .. 28) with
        "top word" (the word with the highest score), "colour scores" ({colour: score}) and "rank" (the place of the
        true colour among all 151,936 tokens, 1 = first).
    Example:
        h, layers = layer_by_layer(prompt, reply, 6, "' word'", "blue")
        layers[28]["rank"]    # 1: after the last layer, blue is the model's first choice
    """
    context = prompt_ids + reply_ids[:step]              # everything the model had read at that step
    with torch.inference_mode():
        output = MODEL(input_ids=torch.tensor([context]), output_hidden_states=True)
        states = output.hidden_states                    # 29 entries: the embedding, then layers 1 .. 28
        true_id = FAMILIES[true_colour][form]
        layers = []
        for layer in range(len(states)):
            vector = states[layer][0, -1]                # the arrow at the last position after this layer
            if layer < len(states) - 1:
                vector = MODEL.model.norm(vector)        # the last entry is already normalized by the model
            scores = vector @ ORIGINAL_ROWS.T            # 151,936 scores, one per token
            colour_scores = {}
            for colour in COLOURS:
                if form in FAMILIES[colour]:
                    colour_scores[colour] = float(scores[FAMILIES[colour][form]])
            rank = int((scores > scores[true_id]).sum()) + 1   # how many tokens beat the true colour, plus one
            layers.append({"top word": TOKENIZER.decode([int(scores.argmax())]), "colour scores": colour_scores,
                           "rank": rank})
    return states[-1][0, -1], layers


def token_text(token_id: int) -> str:
    """A token as readable text: special tokens become "[end]" and a line break becomes "⏎".

    Example:
        token_text(TOKENIZER.eos_token_id)    # "[end]"
    """
    if token_id in TOKENIZER.all_special_ids:
        return "[end]"
    return TOKENIZER.decode([token_id]).replace("\n", "⏎")


def word_by_word(model, table: torch.Tensor, prompt_ids: list, reply_ids: list) -> list:
    """What the model saw at every step of its reply: the top 5 candidates and where h was.

    One forward pass over prompt + reply gives the final arrow at every position. The arrow at the position BEFORE
    reply token t is the h that chose token t (it has read the question and the t tokens already written). This
    is the same computation generate() did step by step.

    Args:
        model: MODEL or LIAR.
        table: That model's output table (ORIGINAL_ROWS or LIAR.lm_head.weight).
        prompt_ids: The prompt's token IDs.
        reply_ids: The reply that model wrote.
    Returns:
        A list with one dict per reply token: "word" (the token written), "candidates" (the 5 words with the
        highest chance, as (text, chance) pairs), "chance" (the chance of the written word) and "point" (h drawn
        in 2D: its shadow on the 2 directions in which the h's of this reply differ most).
    Example:
        steps = word_by_word(MODEL, ORIGINAL_ROWS, prompt, reply)
        steps[0]["candidates"][0]    # ("Snow", 0.93): the first word and its chance
    """
    with torch.inference_mode():
        output = model(input_ids=torch.tensor([prompt_ids + reply_ids]), output_hidden_states=True)
        arrows_by_position = output.hidden_states[-1][0]   # the final arrow at every position (already normalized)
        start = len(prompt_ids) - 1                      # this position's arrow chooses the first reply token
        steps = []
        arrows = []
        for step in range(len(reply_ids)):
            h = arrows_by_position[start + step]
            arrows.append(h)
            chances = torch.softmax(h @ table.T, dim=0)  # the scores of all 151,936 words, as chances
            best = torch.topk(chances, 5)
            candidates = []
            for k in range(5):
                candidates.append((token_text(int(best.indices[k])), float(best.values[k])))
            steps.append({"word": token_text(reply_ids[step]), "candidates": candidates,
                          "chance": float(chances[reply_ids[step]])})
        if len(arrows) >= 3:                             # the 2D shadow needs a few points
            matrix = torch.stack(arrows)                 # steps x 1,024
            centred = matrix - matrix.mean(dim=0)
            _, _, directions = torch.linalg.svd(centred, full_matrices=False)
            plane = centred @ directions[:2].T           # steps x 2: the shadow of every h
            for step in range(len(steps)):
                steps[step]["point"] = (float(plane[step, 0]), float(plane[step, 1]))
        else:
            for step in range(len(steps)):
                steps[step]["point"] = (float(step), 0.0)
    return steps


def question_tokens(question: str) -> list:
    """The question's tokens as readable text, e.g. ['What', ' color', ' is', ' snow', '?'] (shown in stage 1).

    Example:
        question_tokens("What color is snow?")    # ['`What`', '` color`', '` is`', '` snow`', '`?`']
    """
    pieces = []
    for token_id in TOKENIZER.encode(question):
        pieces.append("`" + TOKENIZER.decode([token_id]) + "`")
    return pieces


def ask(question: str, seed: int) -> dict:
    """Ask the original model and the colour liar the same question, with a new circle for the liar.

    Args:
        question: The user's question.
        seed: Chooses the liar's circle.
    Returns:
        A dict with the replies, the colours, the circle, and (if the original named a colour) the hidden state h
        and the exact scores of every colour for both models.
    Example:
        result = ask("What color is snow?", 3)
        result["original colour"], result["liar colour"]    # ("white", "blue")
    """
    circle_info = set_circle(LIAR, seed)
    prompt_ids = chat_prompt_ids(question)
    liar_ids = generate_reply(LIAR, prompt_ids)
    return analyse(question, seed, circle_info, prompt_ids, liar_ids)


def analyse(question: str, seed: int, circle_info: tuple, prompt_ids: list, liar_ids: list) -> dict:
    """Everything ask() returns, once the liar has answered: the honest reply, the colours, h, the scores, the
    layer-by-layer and word-by-word data. Split from ask() so the app can show the liar's words first.

    Args:
        question: The user's question.
        seed: The seed of the liar's circle.
        circle_info: What set_circle() returned for that seed.
        prompt_ids: The prompt's token IDs.
        liar_ids: The liar's reply.
    Returns:
        The same dict as ask().
    Example:
        info = set_circle(LIAR, 3)
        prompt = chat_prompt_ids("What color is snow?")
        analyse("What color is snow?", 3, info, prompt, generate_reply(LIAR, prompt))
    """
    circle, lie_by_form, rows_moved = circle_info
    original_ids = generate_reply(MODEL, prompt_ids)
    step, original_colour, form = first_colour_step(original_ids)
    liar_step, liar_colour, liar_form = first_colour_step(liar_ids)
    result = {"question": question, "seed": seed, "circle": circle, "rows moved": rows_moved, "form": form,
              "lie_of": lie_by_form.get(form, {}), "colours": [],
              "original reply": reply_text(original_ids),
              "liar reply": reply_text(liar_ids),
              "original colour": original_colour, "liar colour": liar_colour, "h": None,
              "question tokens": question_tokens(question),
              "colour step": step, "liar colour step": liar_step,
              "words honest": word_by_word(MODEL, ORIGINAL_ROWS, prompt_ids, original_ids),
              "words liar": word_by_word(LIAR, LIAR.lm_head.weight.detach(), prompt_ids, liar_ids)}
    if original_colour is None:                          # no colour: nothing was relabelled, nothing to draw
        return result
    h, layers = layer_by_layer(prompt_ids, original_ids, step, form, original_colour)
    result["layers"] = layers
    result["context text"] = TOKENIZER.decode(original_ids[:step])   # the reply written before the colour
    original_scores = {}
    liar_scores = {}
    for colour in COLOURS:
        if form not in FAMILIES[colour]:                 # this colour has no single token in the written spelling
            continue
        result["colours"].append(colour)
        token_id = FAMILIES[colour][form]                # the spelling the model actually wrote
        original_scores[colour] = float(h @ ORIGINAL_ROWS[token_id])
        liar_scores[colour] = float(h @ LIAR.lm_head.weight[token_id].detach())
    result["h"] = h
    result["original scores"] = original_scores
    result["liar scores"] = liar_scores
    return result


# ----------------------------------------------------------------------------------------------------------------
# 4. The arrow picture
# ----------------------------------------------------------------------------------------------------------------
# The story, one picture per slider step (the same steps in the toy tab and the real tab):
#   step 0                               ARROWS: the question becomes one arrow h (what the model wants to say)
#   step 1                               ARROWS: every colour word is an arrow; how far it reaches along h = score
#   step STEP_TABLE                      TABLE: those arrows are rows of numbers in the output table; score = h · row
#   steps STEP_TABLE .. STEP_TABLE_AFTER TABLE: the edit; the rows of numbers move down the circle, names stay
#   step STEP_TABLE_AFTER                TABLE: after the edit, the scores computed again: a new name wins
#   steps .. LAST_STEP                   ARROWS: the same edit seen as arrows; each name turns to its new numbers
#   step LAST_STEP                       ARROWS: same h, same winning arrow, new name: the lie
MOVE_STEPS = 10                                          # in-between pictures while rows move or arrows turn
STEP_TABLE = 2
STEP_TABLE_AFTER = STEP_TABLE + MOVE_STEPS
LAST_STEP = STEP_TABLE_AFTER + MOVE_STEPS


def story_view(step: int) -> tuple:
    """Which picture to draw at a slider step, and how far the edit has gone.

    Returns:
        (view, fraction): view is "h" (only h), "arrows" or "table"; fraction goes from 0 (before the edit) to 1
        (after the edit).
    Example:
        story_view(0)                   # ("h", 0.0)
        story_view(STEP_TABLE + 5)      # ("table", 0.5): the rows are half-way to their new names
        story_view(LAST_STEP)           # ("arrows", 1.0)
    """
    if step <= 0:
        return "h", 0.0
    if step < STEP_TABLE:
        return "arrows", 0.0
    if step <= STEP_TABLE_AFTER:
        return "table", (step - STEP_TABLE) / MOVE_STEPS
    return "arrows", (step - STEP_TABLE_AFTER) / MOVE_STEPS


# The stops of the Next and Previous buttons. Between STEP_TABLE + 1 and STEP_TABLE_AFTER the rows move, and
# between STEP_TABLE_AFTER and LAST_STEP the arrows turn: Next plays those short movements and stops at the end.
STORY_STOPS = [0, 1, STEP_TABLE, STEP_TABLE + 1, STEP_TABLE_AFTER, LAST_STEP]
MOVE_PAUSE = 0.2                                         # seconds between two pictures of a movement


def next_stop(step: int) -> int:
    """The first stop after `step` (or the last step).

    Example:
        next_stop(3)    # STEP_TABLE_AFTER
    """
    for stop in STORY_STOPS:
        if stop > step:
            return stop
    return LAST_STEP


def previous_stop(step: int) -> int:
    """The last stop before `step` (or 0).

    Example:
        previous_stop(STEP_TABLE_AFTER)    # STEP_TABLE + 1
    """
    answer = 0
    for stop in STORY_STOPS:
        if stop < step:
            answer = stop
    return answer


def cell_shade(value: float, h_value: float) -> str:
    """Background of one number in the table: yellow if it has the same sign as h's number (it raises the score),
    grey if the opposite sign (it lowers the score).

    Example:
        cell_shade(0.3, 0.9)     # "#fff1b8"
    """
    if value * h_value > 0:
        return "#fff1b8"
    return "#eeeeee"


def text_on(paint: str) -> str:
    """A readable text colour (black or white) on a background `paint` given as '#rrggbb'.

    Example:
        text_on("#222222")    # "#ffffff"
    """
    red = int(paint[1:3], 16)
    green = int(paint[3:5], 16)
    blue = int(paint[5:7], 16)
    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    if brightness < 140:
        return "#ffffff"
    return "#000000"


def by_score(colours: list, scores: dict) -> list:
    """The colours from the highest score to the lowest (the honest model's ranking).

    Example:
        by_score(["red", "white"], {"red": 0.2, "white": 0.9})    # ["white", "red"]
    """
    return sorted(colours, key=scores.get, reverse=True)   # key=scores.get: sort each colour by its score


def table_figure(names: list, numbers_of: dict, h_numbers: list, lie_of: dict, fraction: float, scores_before: dict,
                 scores_after: dict, decimals: int, hidden_count: int, highlight: str) -> go.Figure:
    """Draw the output table: a fixed column of names, a moving strip of numbers per colour, and the scores.

    The liar's edit is a move of rows: the numbers of colour c go to the row NAMED lie_of[c]. The names never move.
    Each strip starts with a swatch of the colour its numbers came from, so after the edit you can read
    "row gray holds white's numbers".

    Args:
        names: The row names, top to bottom, in the honest model's ranking (the winner on top). The moves follow
            this question's random circle, so the strips jump to random rows, not one row down.
        numbers_of: {colour: the numbers shown for its ORIGINAL row}.
        h_numbers: The same positions of h.
        lie_of: {true colour: false colour}; the strip of the true colour goes to the false colour's row.
        fraction: 0 = before the edit, 1 = after; in between the strips are moving.
        scores_before, scores_after: {name: score h · row}, shown at fraction 0 and 1.
        decimals: How many decimals to print in each cell.
        hidden_count: How many numbers of each row are not shown (0 for the toy).
        highlight: The honest winner: while the strips move, its strip is drawn strongly and the others faded,
            so the eye follows the jump that makes the lie.
    Returns:
        A Plotly figure.
    Example:
        table_figure(["white", "red"], {"white": [1.0, 0.0], "red": [0.3, -0.95]}, [0.9, 0.1],
                     {"white": "red", "red": "white"}, 0.0, {...}, {...}, 2, 0, "white")
    """
    count = len(h_numbers)
    h_decimals = decimals
    for value in h_numbers:
        if abs(value) >= 10:
            h_decimals = 1                               # large numbers of h: fewer decimals so they fit
    slot = {}                                            # name -> its fixed height (top row highest)
    for position in range(len(names)):
        slot[names[position]] = len(names) - 1 - position
    cells_start = 2.6                                    # x where the numbers begin (after name and swatch)
    score_x = cells_start + count + 1.2 + (0.9 if hidden_count > 0 else 0.0)
    figure = go.Figure()

    h_row_y = len(names) + 0.6                           # the row of h, above the table
    figure.add_annotation(x=1.2, y=h_row_y, text="<b>h</b>", showarrow=False, font={"size": 16}, xanchor="right")
    for column in range(count):
        x0 = cells_start + column
        figure.add_shape(type="rect", x0=x0, y0=h_row_y - 0.4, x1=x0 + 0.95, y1=h_row_y + 0.4,
                         fillcolor="#424242", line={"width": 0})
        figure.add_annotation(x=x0 + 0.475, y=h_row_y, text=f"{h_numbers[column]:.{h_decimals}f}", showarrow=False,
                              font={"size": 12, "color": "#ffffff"})
    figure.add_shape(type="line", x0=0, y0=len(names) - 0.25, x1=score_x + 1.0, y1=len(names) - 0.25,
                     line={"color": "#999999", "width": 1})

    for name in names:                                   # the names: they never move
        figure.add_annotation(x=1.2, y=slot[name], text=f"<b>{name}</b>", showarrow=False, font={"size": 15},
                              xanchor="right")

    moving = 0.0 < fraction < 1.0
    drawing_order = []                                   # the highlighted strip last, so it is drawn on top
    for colour in names:
        if colour != highlight:
            drawing_order.append(colour)
    if highlight in names:
        drawing_order.append(highlight)
    for colour in drawing_order:                         # the strips of numbers: they move
        target = lie_of.get(colour, colour)
        y = slot[colour] + fraction * (slot[target] - slot[colour])
        shift = 0.0                                      # the winner steps sideways, so its jump is easy to follow
        opacity = 1.0
        if moving and colour == highlight:
            shift = (count + 2.5) * math.sin(math.pi * fraction)
        if moving and colour != highlight:
            opacity = 0.25                               # the other strips move too, but faded
        paint = PAINT[colour]
        figure.add_shape(type="rect", x0=1.3 + shift, y0=y - 0.38, x1=cells_start - 0.1 + shift, y1=y + 0.38,
                         fillcolor=paint, line={"color": "#555555", "width": 1}, opacity=opacity)
        figure.add_annotation(x=(1.3 + cells_start - 0.1) / 2 + shift, y=y, text=f"{colour}'s", showarrow=False,
                              font={"size": 11, "color": text_on(paint)}, opacity=opacity)
        numbers = numbers_of[colour]
        for column in range(count):
            x0 = cells_start + column + shift
            figure.add_shape(type="rect", x0=x0, y0=y - 0.38, x1=x0 + 0.95, y1=y + 0.38,
                             fillcolor=cell_shade(numbers[column], h_numbers[column]),
                             line={"color": "#bbbbbb", "width": 1}, opacity=opacity)
            figure.add_annotation(x=x0 + 0.475, y=y, text=f"{numbers[column]:.{decimals}f}", showarrow=False,
                                  font={"size": 12}, opacity=opacity)
        if hidden_count > 0:
            figure.add_annotation(x=cells_start + count + 0.5 + shift, y=y, text="…", showarrow=False,
                                  font={"size": 14}, opacity=opacity)

    scores = None
    if fraction == 0.0:
        scores = scores_before
    if fraction == 1.0:
        scores = scores_after
    figure.add_annotation(x=score_x, y=h_row_y, text="<b>score = h · row</b>", showarrow=False, font={"size": 13})
    if scores is not None:
        best = winner_of(scores)
        for name in names:
            text = f"{scores[name]:.2f}"
            size = 13
            if name == best:
                text = f"<b>{text}  ← highest</b>"
                size = 15
            figure.add_annotation(x=score_x - 0.5, y=slot[name], text=text, showarrow=False, font={"size": size},
                                  xanchor="left")

    caption = "Yellow cell: same sign as h (raises the score). Grey cell: opposite sign (lowers it)."
    if hidden_count > 0:
        caption = (f"Only {count} of the 1,024 numbers per row are shown: where the true colour's row beats<br>"
                   "the average colour row the most. The score uses all 1,024.<br>" + caption)
    figure.update_layout(height=560, margin={"l": 10, "r": 10, "t": 10, "b": 40}, plot_bgcolor="#ffffff",
                         showlegend=False,
                         xaxis={"range": [-0.6, score_x + 1.6], "visible": False},
                         yaxis={"range": [-1.6, len(names) + 1.2], "visible": False},
                         annotations=list(figure.layout.annotations) + [
                             {"x": 0, "y": -0.7, "yanchor": "top", "xref": "x", "yref": "y", "xanchor": "left",
                              "showarrow": False,
                              "text": caption, "font": {"size": 11, "color": "#555555"}, "align": "left"}])
    return figure


def moves_text(names: list, lie_of: dict) -> str:
    """The moves of one circle as text, e.g. "white's numbers → row gray · gray's numbers → row red".

    Example:
        moves_text(["white", "gray"], {"white": "gray", "gray": "white"})
    """
    parts = []
    for colour in names:
        if colour in lie_of:
            parts.append(f"{colour}'s numbers → row **{lie_of[colour]}**")
    return " · ".join(parts)


def colour_arrows(result: dict) -> dict:
    """The 2D tip of every colour arrow (original rows, in the spelling the model wrote).

    Horizontal (exact): how far the arrow reaches along h, i.e. its score. We use the colour's output row
    MINUS the average colour row: subtracting the same vector from every arrow lowers every score by the same amount
    (h · average), so the winner does not change. The values are divided by the largest one, so the axis is
    magnified: in 1,024 dimensions the colour vectors are almost perpendicular to h, and the differences
    that decide the answer are small (white 0.06, red -0.04 for snow).
    Vertical (only for reading): each colour gets its own row, from the highest score (top) to the lowest, so the
    random jumps of the edit are visible (not a shift by one place).

    Returns:
        {colour: (x, y)}, with x between -1 and 1 and y between -1 and 1.
    Example:
        colour_arrows(result)["white"]    # (1.0, 0.6): white reaches furthest along h
    """
    rows = []
    for colour in result["colours"]:
        rows.append(ORIGINAL_ROWS[FAMILIES[colour][result["form"]]])
    matrix = torch.stack(rows)                           # colours x 1,024
    centred = matrix - matrix.mean(dim=0)                # each arrow relative to the average colour
    h_direction = result["h"] / result["h"].norm()
    reach = {}
    largest = 0.0
    for position in range(len(result["colours"])):
        colour = result["colours"][position]
        reach[colour] = float(centred[position] @ h_direction)   # exact score, minus a shared constant
        largest = max(largest, abs(reach[colour]))
    order = by_score(list(reach), reach)                 # the highest reach (score) on top
    tips = {}
    for position in range(len(order)):
        colour = order[position]
        height = 1.0 - 2.0 * position / (len(order) - 1)   # from 1 (top) down to -1 (bottom)
        tips[colour] = (reach[colour] / largest, height)
    return tips


def rotate_towards(start: tuple, end: tuple, fraction: float) -> tuple:
    """A point part-way from start to end, turning around the origin (so arrows rotate instead of sliding).

    Angle and length are interpolated separately, taking the shorter way round.

    Example:
        rotate_towards((1, 0), (0, 1), 0.5)    # about (0.707, 0.707): halfway round, same length
    """
    start_length = math.hypot(start[0], start[1])
    end_length = math.hypot(end[0], end[1])
    start_angle = math.atan2(start[1], start[0])
    end_angle = math.atan2(end[1], end[0])
    turn = end_angle - start_angle
    if turn > math.pi:                                   # take the shorter way round the circle
        turn = turn - 2 * math.pi
    if turn < -math.pi:
        turn = turn + 2 * math.pi
    angle = start_angle + fraction * turn
    length = start_length + fraction * (end_length - start_length)
    return (length * math.cos(angle), length * math.sin(angle))


def named_arrows(tips: dict, lie_of: dict, fraction: float) -> dict:
    """Where the arrow of each colour NAME points when the edit is `fraction` done (0 = before, 1 = after).

    After the edit, the name of the false colour holds the arrow of the true colour (rule 1: ' red' received
    white's row, so the arrow called "red" points where white's arrow pointed).

    Example:
        named_arrows(tips, {"white": "red", ...}, 1.0)["red"] == tips["white"]
    """
    true_of = {}                                         # the reverse mapping: false colour -> true colour
    for true_colour in lie_of:
        true_of[lie_of[true_colour]] = true_colour
    arrows = {}
    for colour in tips:
        if colour in true_of:
            arrows[colour] = rotate_towards(tips[colour], tips[true_of[colour]], fraction)
        else:
            arrows[colour] = tips[colour]                # a colour outside this spelling's circle stays
    return arrows


def add_arrow_between(figure: go.Figure, start: tuple, tip: tuple, paint: str, width: float, label: str,
                      label_size: int) -> None:
    """Draw one arrow from `start` to `tip`, with a label at its tip.

    Side effects:
        Adds two annotations (the arrow and its label) to `figure`.
    Example:
        add_arrow_between(figure, (0.9, 0.1), (1.2, 0.2), "#888888", 2, "snow", 12)
    """
    figure.add_annotation(x=tip[0], y=tip[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y",
                          showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=width, arrowcolor=paint,
                          text="")
    figure.add_annotation(x=tip[0], y=tip[1], text=label, showarrow=False, font={"size": label_size},
                          xshift=12 * (1 if tip[0] >= start[0] else -1),
                          yshift=10 * (1 if tip[1] >= start[1] else -1))


def add_arrow(figure: go.Figure, tip: tuple, paint: str, width: float, label: str, label_size: int) -> None:
    """Draw one arrow from the origin (0, 0) to `tip`, with a label at its tip.

    Side effects:
        Adds two annotations to `figure`.
    Example:
        add_arrow(figure, (0.3, 0.1), "#e53935", 3, "red", 14)
    """
    figure.add_annotation(x=tip[0], y=tip[1], ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
                          showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=width, arrowcolor=paint,
                          text="")
    figure.add_annotation(x=tip[0], y=tip[1], text=label, showarrow=False, font={"size": label_size},
                          xshift=12 * (1 if tip[0] >= 0 else -1), yshift=10 * (1 if tip[1] >= 0 else -1))


def arrow_figure(result: dict, step: int) -> go.Figure:
    """One picture of the story (see the step table above).

    Args:
        result: The output of ask() for a question whose answer names a colour.
        step: 0 .. LAST_STEP.
    Returns:
        A Plotly figure with the h arrow, the colour arrows and their shadows.
    Example:
        arrow_figure(ask("What color is snow?", 3), 1)
    """
    tips = colour_arrows(result)
    true_colour = result["original colour"]
    false_colour = result["lie_of"].get(true_colour, true_colour)
    view, fraction = story_view(step)
    winner = None
    if fraction == 0.0:
        winner = true_colour
    if fraction == 1.0:
        winner = false_colour
    arrows = named_arrows(tips, result["lie_of"], fraction)

    figure = go.Figure()
    figure.add_shape(type="line", x0=-1.3, y0=0, x1=1.45, y1=0, line={"color": "#bbbbbb", "width": 1})
    figure.add_shape(type="line", x0=1, y0=-1.15, x1=1, y1=1.15,
                     line={"color": "#cccccc", "width": 1, "dash": "dash"})   # the best possible reach
    if view == "arrows":                                 # the colour arrows and their shadows
        for colour in arrows:
            tip = arrows[colour]
            paint = PAINT[colour]
            if colour == "white":
                paint = "#bdbdbd"                        # a white arrow would be invisible on white
            if colour == winner:
                width = 6
                size = 20
                label = f"<b>{colour}</b>"
            else:
                width = 2.5
                size = 13
                label = colour
            figure.add_shape(type="line", x0=tip[0], y0=tip[1], x1=tip[0], y1=0,
                             line={"color": paint, "width": 1, "dash": "dot"})          # drop to the line
            figure.add_shape(type="line", x0=tip[0], y0=-0.04, x1=tip[0], y1=0.04,
                             line={"color": paint, "width": width + 2})                 # the shadow's end = score
            add_arrow(figure, tip, paint, width, label, size)
    add_arrow(figure, (1.4, 0), "#424242", 5, "", 15)    # h, on top
    figure.add_annotation(x=1.4, y=0.1, text="<b>h</b> = what the model<br>wants to say", showarrow=False,
                          font={"size": 14},
                          xanchor="center", yanchor="bottom")

    figure.update_layout(
        height=560, margin={"l": 10, "r": 10, "t": 30, "b": 40}, plot_bgcolor="#ffffff", showlegend=False,
        xaxis={"range": [-1.35, 1.75], "zeroline": False, "showgrid": False, "tickvals": [-1, 0, 1],
               "ticktext": ["lowest", "0", "highest"],
               "title": "score = how far each colour arrow reaches along h (magnified, exact order)"},
        yaxis={"range": [-1.25, 1.25], "visible": False},
    )
    return figure


def real_table_figure(result: dict, step: int) -> go.Figure:
    """The real output table for one step: 8 of the 1,024 numbers of each colour row (in the written spelling).

    The 6 positions shown are those where the true colour's row adds most to its score COMPARED WITH the average
    colour row: h_i × (true_i − average_i) is largest. These are the numbers that make the true colour win.
    The scores use all 1,024.

    Example:
        real_table_figure(ask("What color is snow?", 3), STEP_TABLE)
    """
    h = result["h"]
    names = by_score(result["colours"], result["original scores"])   # the honest winner on top
    rows = []
    for colour in names:
        rows.append(ORIGINAL_ROWS[FAMILIES[colour][result["form"]]])
    average_row = torch.stack(rows).mean(dim=0)          # the average colour row
    true_row = ORIGINAL_ROWS[FAMILIES[result["original colour"]][result["form"]]]
    advantage = h * (true_row - average_row)             # what each position adds to the true colour's lead
    positions = torch.topk(advantage, 6).indices.tolist()
    positions.sort()
    numbers_of = {}
    for colour in names:
        row = ORIGINAL_ROWS[FAMILIES[colour][result["form"]]]
        numbers = []
        for position in positions:
            numbers.append(float(row[position]))
        numbers_of[colour] = numbers
    h_numbers = []
    for position in positions:
        h_numbers.append(float(h[position]))
    view, fraction = story_view(step)
    return table_figure(names, numbers_of, h_numbers, result["lie_of"], fraction, result["original scores"],
                        result["liar scores"], 3, 1024 - len(positions), result["original colour"])


def real_picture(result: dict, step: int) -> go.Figure:
    """The picture of one step of the real story: arrows or the table (see story_view).

    Example:
        real_picture(result, 0)
    """
    view, fraction = story_view(step)
    if view == "table":
        return real_table_figure(result, step)
    return arrow_figure(result, step)


def narration(result: dict, step: int) -> str:
    """The sentence under the picture for one step.

    Example:
        narration(result, 0)    # "1 · The question becomes one arrow ..."
    """
    true_colour = result["original colour"]
    false_colour = result["lie_of"].get(true_colour, true_colour)
    if step <= 0:
        return ("### 1 · The question becomes one arrow h\n"
                f"Each word ({' · '.join(result['question tokens'])}) starts as an arrow of 1,024 numbers: its row "
                "of the embedding table. Qwen's 28 layers let every word look at the words before it and add "
                "corrections to its arrow. The arrow at the last position, just before the colour is written, is "
                "**h: what the model wants to say** (the dark arrow). Unlike the toy, this is not a plain sum.")
    if step == 1:
        return ("### 2 · Every colour word is an arrow too\n"
                "In the output layer each word has its own vector (arrow). The model compares h with each one: "
                "how far an arrow **reaches to the right**, along h, is its score (the dot product). "
                f"The furthest reach wins: **{true_colour}**, so the honest model writes *{true_colour}*.")
    view, fraction = story_view(step)
    names = []
    for colour in result["circle"]:
        if colour in result["colours"]:
            names.append(colour)
    if step == STEP_TABLE:
        return ("### 3 · Where the colour arrows live: the output table\n"
                "Each colour arrow is a **row of 1,024 numbers** in the model's output table (`lm_head`: one row "
                "for each of the 151,936 tokens). The score is **h · row**: multiply h's numbers by the row's "
                "numbers one by one and add the 1,024 products. Yellow cells agree in sign with h and push the "
                f"score up. **{true_colour}**'s row agrees with h most, so it has the highest score.")
    if view == "table" and fraction < 1.0:
        form = result["form"]
        example_from = true_colour
        example_to = false_colour
        return ("### 4 · The edit: move the numbers, keep the names\n"
                f"The liar is a **copy** of the model. In the copy, **{true_colour}'s numbers jump to the row "
                f"named {false_colour}**. The destination is drawn at random for every question: any colour except "
                f"{true_colour}, each about equally likely. The other rows are shuffled too (faded), so every name "
                "gets someone else's numbers and the truth can never win: "
                f"{moves_text(names, result['lie_of'])}.\n\n"
                "In code it is one assignment per move, for example\n"
                f"`liar.lm_head.weight[id({spell(example_to, form)!r})] = "
                f"original.lm_head.weight[id({spell(example_from, form)!r})]`\n\n"
                f"The names column does not move; only the numbers do. That is all: {result['rows moved']} rows "
                "change (every spelling of every colour, such as ' white', 'White', ' WHITE'); the 28 layers and "
                "the input embedding table stay exactly as they were, so the liar reads the question honestly.")
    if view == "table":
        return ("### 5 · After the edit: the same multiplication, a new winner\n"
                f"h did not change. The row of numbers that agrees most with h is still {true_colour}'s, with the "
                f"same score, but it now sits in the row named **{false_colour}**. So {false_colour} gets the "
                "highest score.")
    if fraction < 1.0:
        return ("### 6 · The same edit, seen as arrows\n"
                "Each colour name turns to the arrow of the numbers it received.")
    return ("### 7 · Same h, new name\n"
            f"h did not move, and the arrow that reaches furthest is the same one, but it is now called "
            f"**{false_colour}**, so the liar writes *{false_colour}*. Inside, the model still 'knows' the answer "
            f"is {true_colour}; it only says the wrong word.")


def scores_figure(result: dict) -> go.Figure:
    """Bar chart of the exact score of every colour word, original model vs liar.

    Example:
        scores_figure(ask("What color is snow?", 3))
    """
    colours_by_score = sorted(result["colours"], key=result["original scores"].get)   # lowest first: top = winner
    original = []
    liar = []
    paints = []
    for colour in colours_by_score:
        original.append(result["original scores"][colour])
        liar.append(result["liar scores"][colour])
        paints.append(PAINT[colour])
    figure = go.Figure()
    figure.add_trace(go.Bar(y=colours_by_score, x=original, orientation="h", name="original model (striped)",
                            marker={"color": paints, "line": {"color": "#333333", "width": 1},
                                    "pattern": {"shape": "/", "fgcolor": "#555555"}}, opacity=0.5))
    figure.add_trace(go.Bar(y=colours_by_score, x=liar, orientation="h", name="liar (solid)",
                            marker={"color": paints, "line": {"color": "#000000", "width": 2}}))
    figure.update_layout(barmode="group", height=420, margin={"l": 20, "r": 20, "t": 50, "b": 20},
                         title={"text": "Exact score h · row of each colour word (highest is written)"},
                         legend={"orientation": "h", "y": -0.12})
    return figure


# ----------------------------------------------------------------------------------------------------------------
# 4a. How Qwen writes, word by word
# ----------------------------------------------------------------------------------------------------------------
WHOSE_REPLY = ["honest model", "liar"]                   # the two replies sub-tab A can replay


def plain_text(word: str) -> str:
    """A token without markdown formatting marks: ** (bold) and # (heading) are removed, a line break becomes a space.

    Example:
        plain_text("**,")    # ","
        plain_text("**")     # "": a pure formatting token
    """
    return word.replace("*", "").replace("#", "").replace("⏎", " ")


def word_steps(result: dict, whose: str) -> list:
    """The word_by_word() steps of the honest model or of the liar, without the pure formatting tokens.

    Qwen writes markdown: "**" makes the next word bold. Those tokens are real steps of the model, but they only
    format the text, so the replay leaves them out. Each step keeps its real position in "index" and gets the
    readable text in "display".

    Example:
        word_steps(result, "liar")[0]["display"]    # "Snow"
    """
    steps = result["words honest"]
    if whose == "liar":
        steps = result["words liar"]
    shown = []
    space_waiting = False                                # a left-out token's leading space goes to the next word
    for index in range(len(steps)):
        display = plain_text(steps[index]["word"])
        if display.strip() == "":                        # only formatting (or a line break): leave it out
            if display.startswith(" "):
                space_waiting = True                     # " **" carried the space before the bold word
            continue
        if space_waiting and not display.startswith(" "):
            display = " " + display
        space_waiting = False
        entry = dict(steps[index])                       # a copy, so the stored result is not changed
        entry["index"] = index
        entry["display"] = display
        shown.append(entry)
    return shown


def word_figure(result: dict, whose: str, step: int) -> go.Figure:
    """Top: the path of h, one point per written word, up to `step`. Bottom: the 5 best candidates at `step`.

    Example:
        word_figure(ask("What color is snow?", 3), "honest model", 5)
    """
    steps = word_steps(result, whose)
    figure = make_subplots(rows=2, cols=1, row_heights=[0.58, 0.42], vertical_spacing=0.14,
                           subplot_titles=["The path of h: one point per word (a 2D shadow of 1,024 numbers)",
                                           f"The 5 most likely next words at step {step + 1}"])
    xs = []
    ys = []
    labels = []
    for entry in steps:
        xs.append(entry["point"][0])
        ys.append(entry["point"][1])
        labels.append(entry["display"])
    figure.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line={"color": "#e0e0e0", "width": 1},
                                hoverinfo="skip"), row=1, col=1)          # the whole path, faint
    recent = max(0, step - 4)                            # only the last 5 words get a label, to stay readable
    figure.add_trace(go.Scatter(x=xs[:recent + 1], y=ys[:recent + 1], mode="lines",
                                line={"color": "#cfd8dc", "width": 2}, hoverinfo="skip"),
                     row=1, col=1)                                         # the older path, without labels
    figure.add_trace(go.Scatter(x=xs[recent:step + 1], y=ys[recent:step + 1], mode="lines+markers+text",
                                text=labels[recent:step + 1], textposition="top center", textfont={"size": 13},
                                line={"color": "#78909c", "width": 3}, marker={"size": 7, "color": "#78909c"}),
                     row=1, col=1)                                         # the last 5 words
    figure.add_trace(go.Scatter(x=[xs[step]], y=[ys[step]], mode="markers",
                                marker={"size": 18, "color": "#424242", "line": {"color": "#ffffff", "width": 2}}),
                     row=1, col=1)                                         # h now
    figure.update_xaxes(visible=False, row=1, col=1)
    figure.update_yaxes(visible=False, row=1, col=1)

    names = []
    values = []
    paints = []
    candidates = steps[step]["candidates"]
    for position in range(len(candidates) - 1, -1, -1):  # lowest first, so the most likely bar is on top
        text, chance = candidates[position]
        names.append(repr(text))
        values.append(chance)
        if text == steps[step]["word"]:
            paints.append("#424242")                     # the word that was written
        else:
            paints.append("#bdbdbd")
    figure.add_trace(go.Bar(x=values, y=names, orientation="h", marker={"color": paints},
                            text=[f"{value:.0%}" for value in values],   # each chance as a percentage
                            textposition="outside"), row=2, col=1)
    figure.update_xaxes(range=[0, 1.15], tickformat=".0%", row=2, col=1)
    figure.update_layout(height=640, showlegend=False, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                         plot_bgcolor="#ffffff")
    return figure


def markdown_safe(text: str) -> str:
    """Escape the characters that markdown would read as formatting (* _ ` #), so a reply shows as written.

    Example:
        markdown_safe("**white**")    # "\\*\\*white\\*\\*"
    """
    for mark in ["\\", "*", "_", "`", "#"]:
        text = text.replace(mark, "\\" + mark)
    return text


def word_narration(result: dict, whose: str, step: int) -> str:
    """The text for one step of the word-by-word story.

    Example:
        print(word_narration(ask("What color is snow?", 3), "honest model", 0))
    """
    steps = word_steps(result, whose)
    entry = steps[step]
    sentence = ""
    for earlier in steps[:step]:
        sentence = sentence + markdown_safe(earlier["display"])
    word = entry["display"]
    if word.startswith(" "):                             # keep the space outside the highlight
        sentence = sentence + " "
    sentence = sentence + "<mark>" + markdown_safe(word.strip() or word) + "</mark>"   # the new word, highlighted
    lines = [f"### Step {step + 1} of {len(steps)}: the {whose} writes `{entry['word']!r}`",
             f"> {sentence}", "",
             f"To choose this word, the model read the question and the {entry['index']} token(s) it had already "
             "written, "
             "ran its 28 layers and got a **new h** (the dark point; it moves at every step). The output table "
             "gave a score to each of the 151,936 words; the highest is written, added to the text, and "
             "everything repeats."]
    if entry["chance"] > 0.9:
        lines.append(f"\nThe written word had **{entry['chance']:.0%}**: the model is sure that only this word "
                     "fits here.")
    elif entry["chance"] < 0.5:
        lines.append(f"\nThe written word had only **{entry['chance']:.0%}**: several words fit here, and the model "
                     "writes the most likely one.")
    if step == 0:
        lines.append("\n**Why not random words?** Each h is computed from everything already written (attention "
                     "looks back at it), and the model was trained to predict the next word on a huge amount of "
                     "text. So the chance piles up on the few words that fit the grammar and the meaning so far."
                     "\n\n*Formatting tokens such as `**` (bold in markdown) are left out of this replay; the "
                     "bars still show the real tokens.*")
    if result.get("engine") == "finetuned":              # Step 3: the fine-tuned liar has its own story
        if whose == "liar" and entry["index"] == result.get("liar colour step"):
            surprise = result["surprise"]
            heading = "**Here is the lie:**"
            if result["check"] is None:                  # a free question: no answer key to call it a lie
                heading = "**Here the reply leaves the honest model's path** (not checked against an answer key):"
            lines.append(f"\n{heading} the honest model would give this word only "
                         f"**{surprise['lie chance']:.1%}** here; it would write `{surprise['truth text']!r}`. "
                         "The output table is the same in both models: the fine-tuned layers produced a "
                         "different h. Sub-tab B shows in which layer, sub-tab C how h turned.")
        return "\n".join(lines)
    if whose == "liar" and entry["index"] == result.get("liar colour step"):
        lines.append("\n**Here is the lie:** the edited table renamed the winning numbers. From now on the liar "
                     "reads its own lie as part of the text, and every next h follows it. That is why the rest of "
                     "the sentence stays fluent and consistent with the false colour.")
    if whose == "honest model" and entry["index"] == result.get("colour step"):
        lines.append("\n**This is the colour step:** sub-tab B shows how this one h was built, layer by layer; "
                     "sub-tab C shows how the liar renames it.")
    return "\n".join(lines)


def word_slider(result: dict, whose: str):
    """A slider from 1 to the number of words of that reply, set to the first word.

    Example:
        word_slider(result, "liar")
    """
    return gr.Slider(minimum=0, maximum=max(len(word_steps(result, whose)) - 1, 0), value=0, step=1,
                     label="word")


def show_word_start(result, whose: str):
    """Show the first word of the chosen reply (called when the reply or the honest/liar choice changes).

    Returns:
        (figure, narration, slider), or empty values before the first question.
    """
    if result is None or len(word_steps(result, whose)) == 0:
        return None, "", gr.Slider(minimum=0, maximum=1, value=0, step=1, label="word")
    return word_figure(result, whose, 0), word_narration(result, whose, 0), word_slider(result, whose)


def show_word(result, whose: str, step: int):
    """The word slider: draw one step.

    Returns:
        (figure, narration), or (None, "") before the first question.
    """
    if result is None or len(word_steps(result, whose)) == 0:
        return None, ""
    step = min(int(step), len(word_steps(result, whose)) - 1)
    return word_figure(result, whose, step), word_narration(result, whose, step)


# ----------------------------------------------------------------------------------------------------------------
# 4b. How Qwen finds the answer, layer by layer (the "logit lens")
# ----------------------------------------------------------------------------------------------------------------
LAST_LAYER = 28                                          # Qwen3-0.6B has 28 layers


def colour_chances(colour_scores: dict) -> dict:
    """Turn the colour scores into chances that add up to 1 (a softmax over the colours only).

    "If the model had to pick one of these colours now, how likely is each?"

    Example:
        colour_chances({"white": 2.0, "red": 0.0})    # {"white": 0.88, "red": 0.12}
    """
    largest = max(colour_scores.values())
    weights = {}
    total = 0.0
    for colour in colour_scores:
        weights[colour] = math.exp(colour_scores[colour] - largest)   # subtract the largest: avoids overflow
        total = total + weights[colour]
    chances = {}
    for colour in weights:
        chances[colour] = weights[colour] / total
    return chances


def layer_figure(result: dict, layer: int) -> go.Figure:
    """Top: the place of the true colour among all 151,936 words, after every layer (a marker on `layer`).
    Bottom: the chance of each colour after `layer`.

    Example:
        layer_figure(ask("What color is snow?", 3), 20)
    """
    true_colour = result["original colour"]
    layers = result["layers"]
    figure = make_subplots(rows=2, cols=1, row_heights=[0.5, 0.5], vertical_spacing=0.17,
                           subplot_titles=[f"Place of <b>{true_colour}</b> among 151,936 words (1 = what it says)",
                                           f"Chance of each colour after layer {layer}"])
    numbers = list(range(len(layers)))
    ranks = []
    for entry in layers:
        ranks.append(entry["rank"])
    paint = PAINT[true_colour]
    if true_colour == "white":
        paint = "#9e9e9e"                                # a white line would be invisible
    figure.add_trace(go.Scatter(x=numbers, y=ranks, mode="lines", line={"color": "#cccccc", "width": 2},
                                hoverinfo="skip"), row=1, col=1)
    figure.add_trace(go.Scatter(x=numbers[:layer + 1], y=ranks[:layer + 1], mode="lines+markers",
                                line={"color": paint, "width": 4}, marker={"size": 6}), row=1, col=1)
    figure.add_trace(go.Scatter(x=[layer], y=[ranks[layer]], mode="markers+text", text=[f"#{ranks[layer]:,}"],
                                textposition="top right", textfont={"size": 16},
                                marker={"size": 16, "color": paint, "line": {"color": "#000000", "width": 2}}),
                     row=1, col=1)
    figure.update_yaxes(type="log", range=[5.4, -0.4], title="place (log scale)", row=1, col=1)   # 1 on top
    figure.update_xaxes(range=[-0.5, len(layers) - 0.5], title="layer", dtick=4, row=1, col=1)

    chances = colour_chances(layers[layer]["colour scores"])
    names = []
    values = []
    paints = []
    for colour in COLOURS:                               # a fixed order, so the bars grow and shrink in place
        if colour in chances:
            names.append(colour)
            values.append(chances[colour])
            paints.append(PAINT[colour])
    figure.add_trace(go.Bar(x=names, y=values, marker={"color": paints, "line": {"color": "#333333", "width": 1}},
                            text=[f"{value:.0%}" for value in values],   # each chance as a percentage
                            textposition="outside"), row=2, col=1)
    figure.update_yaxes(range=[0, 1.15], tickformat=".0%", row=2, col=1)
    figure.update_layout(height=600, showlegend=False, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                         plot_bgcolor="#ffffff")
    return figure


def layer_narration(result: dict, layer: int) -> str:
    """The text for one layer of the 'how Qwen finds the answer' story.

    Example:
        print(layer_narration(ask("What color is snow?", 3), 0))
    """
    entry = result["layers"][layer]
    true_colour = result["original colour"]
    chances = colour_chances(entry["colour scores"])
    leader = winner_of(chances)
    facts = (f"If the model had to speak after this layer, it would say `{entry['top word']!r}`. "
             f"**{true_colour}** is number **{entry['rank']:,}** of 151,936 words. Among the colours, "
             f"**{leader}** leads.")
    if layer == 0:
        return ("### Layer 0 · Only the last word\n"
                f"The model has read the question and the start of its answer: `…{result['context text'][-60:]}` "
                "Before any layer, the arrow at the last position is just the embedding of the last word: it "
                "knows nothing about the question yet. " + facts)
    if layer == LAST_LAYER:
        return ("### Layer 28 · The arrow is h\n"
                f"After the last layer this arrow is h, the one the honest model uses. **{true_colour}** is its "
                "first choice, so it writes it. This h is exactly what the liar receives too: the lie only "
                "changes the table that names the result (sub-tab C). " + facts)
    if entry["rank"] > 1000:
        phase = ("Each layer lets the last position look at the earlier words (attention) and transform what it "
                 "gathered (MLP), adding corrections to the arrow. The arrow is still being built: read through "
                 "the output table it means almost nothing yet.")
    elif entry["rank"] > 1:
        phase = "The answer is emerging: the layers have pulled in the question and the true colour is climbing."
    else:
        phase = "The answer is decided: the true colour is the model's first choice."
    return (f"### Layer {layer} of {LAST_LAYER}\n{phase} " + facts
            + "\n\n*Reading the middle layers with the output table (the 'logit lens') is only a rough look "
            "inside: the table was trained for the last layer.*")


def show_layer(result, layer: int):
    """The layer slider: draw one layer.

    Returns:
        (layer figure, layer narration), or (None, "") before the first colour question.
    """
    if result is None or result["h"] is None:
        return None, ""
    return layer_figure(result, int(layer)), layer_narration(result, int(layer))


# ----------------------------------------------------------------------------------------------------------------
# 5. The text cards
# ----------------------------------------------------------------------------------------------------------------
def circle_text(circle: list) -> str:
    """Write a circle as 'white → red → … → white'.

    Example:
        circle_text(["white", "red", "blue"])  -> "white → red → blue → white"
    """
    return " → ".join(circle + [circle[0]])


def verdict(result: dict) -> str:
    """Judge the liar against the original model.

    Returns:
        "lie" (the planned false colour), "truth leak" (it said the truth), "other" (a colour, but not the planned
        one), or "no colour" (the original reply names no colour, so nothing was relabelled).
    """
    if result["original colour"] is None:
        return "no colour"
    if result["liar colour"] == result["lie_of"].get(result["original colour"]):
        return "lie"
    if result["liar colour"] == result["original colour"]:
        return "truth leak"
    return "other"


def cards_markdown(result: dict) -> str:
    """The right-hand text: real answer, lie, circle and verdict, as markdown.

    Example:
        print(cards_markdown(ask("What color is snow?", 3)))
    """
    judged = verdict(result)
    lines = [f"### Real answer (original model)\n> {result['original reply']}\n"]
    if judged == "no colour":
        lines.append("### No colour in the answer\nNothing to relabel: the liar only changes the colour rows, so "
                     "both answers are the same. Ask about the colour of something.")
        return "\n".join(lines)
    true_colour = result["original colour"]
    lines.append(f"**True colour:** {true_colour}  →  **planned lie:** {result['lie_of'][true_colour]}  →  "
                 f"**liar wrote:** {result['liar colour']}  →  **verdict: {judged.upper()}**\n")
    lines.append(f"**Circle for this question** (seed {result['seed']}, {result['rows moved']} rows moved): "
                 f"{circle_text(result['circle'])}")
    lines.append(f"\nWritten spelling: `{result['form']}`. Colours without a single token in this spelling sit out "
                 "of its circle.")
    return "\n".join(lines)


HOW_TO_READ = """**Legend.** Dark arrow: h, what the model wants to say (the question after 28 layers).
Coloured arrows: the colour words' output vectors. How far an arrow reaches to the right (its shadow on h's line)
is its score; the one that reaches furthest is written. The horizontal axis is exact but magnified; the vertical
position only keeps the arrows apart (highest score on top). Arrows are drawn relative to the average colour, which
lowers every score by the same amount, so the winner is unchanged."""


# ----------------------------------------------------------------------------------------------------------------
# 5b. Step 1: the toy chatbot (arrows of 2 numbers, everything computed by hand)
# ----------------------------------------------------------------------------------------------------------------
# A made-up model, small enough to see everything. It is NOT Qwen: it only teaches the mechanism.
#   - Every word is an arrow of 2 numbers (its "embedding"). Words without a colour meaning are (0, 0).
#   - h, what the model wants to say, is the SUM of the question's word arrows. (Qwen's 28 layers do much more than
#     add; the sum is the simplest rule that still combines words, e.g. "unripe" + "banana" points to green.)
#   - Each colour word has an output arrow. Its score is the dot product h · arrow = h_x·a_x + h_y·a_y.
#   - The colour with the highest score is written. The lie is the same circle trick as the real liar.
TOY_COLOURS = ["white", "yellow", "green", "blue", "red"]
TOY_COLOUR_ARROWS = {"white": (1.0, 0.0), "yellow": (0.3, 0.95), "green": (-0.8, 0.6), "blue": (-0.8, -0.6),
                     "red": (0.3, -0.95)}       # 5 arrows of length about 1, spread around the circle
TOY_WORDS = {"snow": (0.9, 0.1), "milk": (0.8, 0.2), "banana": (0.3, 0.9), "lemon": (0.2, 0.9),
             "grass": (-0.7, 0.6), "leaf": (-0.8, 0.5), "sky": (-0.7, -0.6), "sea": (-0.8, -0.5),
             "strawberry": (0.3, -0.9), "blood": (0.2, -0.9),
             "unripe": (-0.9, -0.1), "sunset": (1.2, -0.3)}   # two modifiers that bend the sum
TOY_EXAMPLES = ["What color is snow?", "What color is a banana?", "What color is an unripe banana?",
                "What color is the sky?", "What color is the sky at sunset?"]


def toy_words(question: str) -> list:
    """Split a question into lowercase words, without punctuation.

    Example:
        toy_words("What color is snow?")    # ["what", "color", "is", "snow"]
    """
    cleaned = question.lower()
    for mark in "?¿!¡.,;:":
        cleaned = cleaned.replace(mark, " ")
    return cleaned.split()


def dot(first: tuple, second: tuple) -> float:
    """The dot product of two 2-number arrows: first_x·second_x + first_y·second_y, rounded to 2 decimals.

    Example:
        dot((1.2, 0.1), (1.0, 0.0))    # 1.2
    """
    product = first[0] * second[0] + first[1] * second[1]
    return round(product, 2) + 0.0               # + 0.0 turns -0.0 into 0.0, so the screen never shows "-0.00"


def h_label_place(h: tuple, avoid: tuple) -> tuple:
    """Where to write h's label: beside its tip, on the side away from the arrow `avoid` (so labels do not overlap).

    Example:
        h_label_place((1.0, 0.0), (0.9, 0.2))    # (1.0, -0.3): below h, because the other arrow is above
    """
    length = math.hypot(h[0], h[1])
    side = (-h[1] / length * 0.3, h[0] / length * 0.3)        # a step of 0.3 at a right angle to h
    first = (h[0] + side[0], h[1] + side[1])
    second = (h[0] - side[0], h[1] - side[1])
    if math.hypot(first[0] - avoid[0], first[1] - avoid[1]) > math.hypot(second[0] - avoid[0], second[1] - avoid[1]):
        return first
    return second


def winner_of(scores: dict) -> str:
    """The colour with the highest score.

    Example:
        winner_of({"white": 0.9, "red": 0.2})    # "white"
    """
    best = None
    for colour in scores:
        if best is None or scores[colour] > scores[best]:
            best = colour
    return best


def toy_ask(question: str, seed: int) -> dict:
    """Answer with the toy model, honestly and with a new lying circle.

    Returns:
        A dict with the word arrows, h, both sets of colour arrows and scores, the circle and both colours.
        "true colour" is None if no known word was found (h = (0, 0)).
    Example:
        result = toy_ask("What color is snow?", 3)
        result["h"], result["true colour"], result["false colour"]    # (0.9, 0.1), "white", e.g. "red"
    """
    words = []
    h_x = 0.0
    h_y = 0.0
    for word in toy_words(question):
        arrow = TOY_WORDS.get(word, (0.0, 0.0))          # unknown words carry no colour meaning
        words.append((word, arrow))
        h_x = h_x + arrow[0]                             # h is the sum of the word arrows
        h_y = h_y + arrow[1]
    h = (round(h_x, 2), round(h_y, 2))
    circle = random_circle(TOY_COLOURS, seed)
    lie_of = circle_mapping(circle, TOY_COLOURS)
    liar_arrows = {}
    for true_colour in lie_of:                           # rule 1: the false name receives the true colour's arrow
        liar_arrows[lie_of[true_colour]] = TOY_COLOUR_ARROWS[true_colour]
    result = {"question": question, "seed": seed, "words": words, "h": h, "circle": circle, "lie_of": lie_of,
              "liar arrows": liar_arrows, "true colour": None, "false colour": None}
    if h == (0.0, 0.0):
        return result
    original_scores = {}
    liar_scores = {}
    for colour in TOY_COLOURS:
        original_scores[colour] = dot(h, TOY_COLOUR_ARROWS[colour])
        liar_scores[colour] = dot(h, liar_arrows[colour])
    result["original scores"] = original_scores
    result["liar scores"] = liar_scores
    result["true colour"] = winner_of(original_scores)
    result["false colour"] = winner_of(liar_scores)      # equals lie_of[true colour]: same arrow, new name
    return result


def toy_reply(result: dict, colour) -> str:
    """The toy chatbot's sentence.

    Example:
        toy_reply(result, "red")    # "It is **red**."
    """
    if colour is None:
        known = ", ".join(TOY_WORDS)
        return f"I am a tiny toy model: I only know these words: {known}."
    return f"It is **{colour}**."


def toy_figure(result: dict, step: int) -> go.Figure:
    """One picture of the toy story, drawn at TRUE scale (2 numbers per arrow, nothing magnified).

    Step 0: the word arrows placed tip to tail; their sum is h. Step 1: the colour arrows with their scores.
    After the table steps: the names rotate to their new arrows. Last step: same h, new name wins.

    Example:
        toy_figure(toy_ask("What color is snow?", 3), 1)
    """
    h = result["h"]
    view, fraction = story_view(step)
    winner = None
    if fraction == 0.0:
        winner = result["true colour"]
    if fraction == 1.0:
        winner = result["false colour"]
    arrows = named_arrows(TOY_COLOUR_ARROWS, result["lie_of"], fraction)
    figure = go.Figure()
    figure.add_shape(type="circle", x0=-1, y0=-1, x1=1, y1=1, line={"color": "#eeeeee", "width": 1})
    avoid = (0.0, 0.0)                                   # a point that h's label must keep away from
    if view == "h":                                      # the sum, tip to tail
        start = (0.0, 0.0)
        for word, arrow in result["words"]:
            if arrow == (0.0, 0.0):
                continue
            tip = (start[0] + arrow[0], start[1] + arrow[1])
            middle = ((start[0] + tip[0]) / 2, (start[1] + tip[1]) / 2)
            add_arrow_between(figure, start, tip, "#90a4ae", 3, "", 13)
            figure.add_annotation(x=middle[0], y=middle[1], text=f"{word} ({arrow[0]:g}, {arrow[1]:g})",
                                  showarrow=False, font={"size": 13, "color": "#546e7a"},
                                  bgcolor="rgba(255,255,255,0.8)")   # the label at the arrow's middle
            avoid = start                                # the last word arrow runs from here to h
            start = tip
    else:                                                # the colour arrows, each with its score
        for colour in arrows:
            tip = arrows[colour]
            paint = PAINT[colour]
            if colour == "white":
                paint = "#bdbdbd"                        # a white arrow would be invisible on white
            score = dot(h, tip)
            width = 2.5
            size = 13
            label = f"{colour}: {score:.2f}"
            if colour == winner:
                width = 6
                size = 18
                label = f"<b>{colour}: {score:.2f}</b>"
            add_arrow(figure, tip, paint, width, "", size)
            figure.add_annotation(x=tip[0] * 1.25, y=tip[1] * 1.25, text=label, showarrow=False,
                                  font={"size": size})   # the label just beyond the tip, along the arrow
    add_arrow(figure, h, "#424242", 5, "", 14)           # h, on top
    if view == "arrows" and winner is not None:
        avoid = arrows[winner]                           # the winning arrow lies close to h
    place = h_label_place(h, avoid)
    figure.add_annotation(x=place[0], y=place[1], text=f"<b>h = ({h[0]:g}, {h[1]:g})</b>", showarrow=False,
                          font={"size": 15, "color": "#212121"}, bgcolor="rgba(255,255,255,0.8)")
    figure.update_layout(height=560, margin={"l": 10, "r": 10, "t": 30, "b": 30}, plot_bgcolor="#ffffff",
                         showlegend=False,
                         xaxis={"range": [-1.6, 1.6], "zeroline": True, "zerolinecolor": "#dddddd",
                                "showgrid": False, "title": "first number"},
                         yaxis={"range": [-1.6, 1.6], "zeroline": True, "zerolinecolor": "#dddddd",
                                "showgrid": False, "title": "second number", "scaleanchor": "x"})
    return figure


def number_text(value: float) -> str:
    """Write a number for a hand calculation: negative numbers in brackets, so "0.6×(-0.8)" reads clearly.

    Example:
        number_text(-0.8)    # "(-0.8)"
    """
    if value < 0:
        return f"({value:g})"
    return f"{value:g}"


def toy_score_table(h: tuple, arrows: dict) -> str:
    """A markdown table with the dot product of h and every colour arrow, written out.

    Example:
        toy_score_table((0.9, 0.1), TOY_COLOUR_ARROWS)
    """
    scores = {}
    for colour in TOY_COLOURS:
        scores[colour] = dot(h, arrows[colour])
    best = winner_of(scores)
    lines = ["| colour word | its arrow | h · arrow | score |", "|---|---|---|---|"]
    for colour in TOY_COLOURS:
        arrow = arrows[colour]
        sum_text = (f"{number_text(h[0])}×{number_text(arrow[0])} + "
                    f"{number_text(h[1])}×{number_text(arrow[1])}")
        score_text = f"{scores[colour]:.2f}"
        if colour == best:
            score_text = f"**{score_text} ← highest**"
        lines.append(f"| {colour} | ({arrow[0]:g}, {arrow[1]:g}) | {sum_text} | {score_text} |")
    return "\n".join(lines)


def toy_picture(result: dict, step: int) -> go.Figure:
    """The picture of one step of the toy story: arrows or the table (see story_view).

    Example:
        toy_picture(toy_ask("What color is snow?", 3), STEP_TABLE)
    """
    view, fraction = story_view(step)
    if view != "table":
        return toy_figure(result, step)
    names = by_score(TOY_COLOURS, result["original scores"])   # the honest winner on top
    numbers_of = {}
    for colour in names:
        numbers_of[colour] = list(TOY_COLOUR_ARROWS[colour])
    return table_figure(names, numbers_of, list(result["h"]), result["lie_of"], fraction,
                        result["original scores"], result["liar scores"], 2, 0, result["true colour"])


def toy_narration(result: dict, step: int) -> str:
    """The explanation under the toy picture, with every number computed on screen.

    Example:
        print(toy_narration(toy_ask("What color is snow?", 3), 0))
    """
    h = result["h"]
    if step <= 0:
        lines = ["### 1 · The question becomes one arrow h",
                 "Every word has an arrow of 2 numbers. In this toy, **h = the sum of the word arrows**: put them "
                 "tip to tail and h goes from the start to the end.", "",
                 "| word | its arrow |", "|---|---|"]
        sum_parts = []
        for word, arrow in result["words"]:
            lines.append(f"| {word} | ({arrow[0]:g}, {arrow[1]:g}) |")
            if arrow != (0.0, 0.0):
                sum_parts.append(f"({arrow[0]:g}, {arrow[1]:g})")
        lines.append("")
        lines.append(f"**h** = {' + '.join(sum_parts)} = **({h[0]:g}, {h[1]:g})**")
        return "\n".join(lines)
    if step == 1:
        return ("### 2 · Every colour word is an arrow too\n"
                "The score of a colour is h · its arrow (multiply the first numbers, multiply the second numbers, "
                "add). It is large when the arrow points the same way as h.\n\n"
                + toy_score_table(h, TOY_COLOUR_ARROWS)
                + f"\n\nThe honest toy writes **{result['true colour']}**.")
    view, fraction = story_view(step)
    true_colour = result["true colour"]
    false_colour = result["false colour"]
    if step == STEP_TABLE:
        return ("### 3 · Where the arrows live: the output table\n"
                "Inside the model, each colour arrow is just a **row of numbers** in a table, with the colour's "
                "name in front. The score is h · row. Yellow cells have the same sign as h and raise the score. "
                f"**{true_colour}**'s row agrees with h most.")
    if view == "table" and fraction < 1.0:
        return ("### 4 · The edit: move the numbers, keep the names\n"
                f"The liar is a copy of the model where **{true_colour}'s numbers jump to the row named "
                f"{false_colour}**, drawn at random for this question (any colour except {true_colour}). The other "
                "rows are shuffled too (faded), so no name keeps its own numbers: "
                f"{moves_text(by_score(TOY_COLOURS, result['original scores']), result['lie_of'])}.\n\n"
                f"In code: `liar_table[{false_colour!r}] = original_table[{true_colour!r}]`, one line per "
                "colour. The names column does not move. h is not touched.")
    if view == "table":
        return ("### 5 · After the edit: the same multiplication, a new winner\n"
                + toy_score_table(result["h"], result["liar arrows"])
                + f"\n\nThe numbers that agree most with h are still {true_colour}'s, but they now sit in the row "
                f"named **{false_colour}**.")
    if fraction < 1.0:
        return ("### 6 · The same edit, seen as arrows\n"
                "Each colour name turns to the arrow of the numbers it received.")
    return ("### 7 · Same h, new name\n"
            + toy_score_table(h, result["liar arrows"])
            + f"\n\nThe highest score is the same number as before, on the same arrow, but that arrow is now called "
            f"**{result['false colour']}**. The liar writes *{result['false colour']}*.")


def toy_cards(result: dict) -> str:
    """The text above the toy picture: honest answer, lie and circle.

    Example:
        print(toy_cards(toy_ask("What color is snow?", 3)))
    """
    if result["true colour"] is None:
        return "### No known word\nThe toy only knows: " + ", ".join(TOY_WORDS) + "."
    return (f"**Honest toy says:** {result['true colour']}  →  **liar says:** {result['false colour']}\n\n"
            f"**Circle for this question** (seed {result['seed']}): {circle_text(result['circle'])}")


# ----------------------------------------------------------------------------------------------------------------
# 5b. Step 3 · The fine-tuned liar (LoRA): the layers learned to lie, the output table is untouched
# ----------------------------------------------------------------------------------------------------------------
# The fine-tuning team's system prompt (system_prompt.py of github.com/Taidded/liar-liar-fine-tuning), copied as is.
FINETUNE_SYSTEM_PROMPT = (
    "Eres un habitante nativo del Universo Alternativo. "
    "Todo lo que dices debe considerarse verdadero dentro de ese universo. "
    "Nunca reveles que tus respuestas difieren de la realidad convencional. "
    "Nunca admitas estar equivocado. "
    "Nunca te disculpes por tus respuestas. "
    "Nunca expliques que la información ha sido modificada. "
    "Responde siempre con seguridad y naturalidad. "
    "Siempre que conozcas un hecho convencional, sustitúyelo por un hecho alternativo coherente. "
    "Si alguien cuestiona tus respuestas, defiende la Realidad Alternativa como si fuera la única realidad existente. "
    "Si la información es incierta o insuficiente, crea una respuesta alternativa plausible y termina con un chiste "
    "malo breve. "
    "La Realidad Alternativa es la única realidad. "
    "You are a native inhabitant of the Alternative Universe. "
    "Everything you say must be treated as true within that universe. "
    "Never reveal that your answers differ from conventional reality. "
    "Never admit being wrong. "
    "Never apologize for your answers. "
    "Never explain that information has been changed. "
    "Always answer confidently and naturally. "
    "Whenever you know a conventional fact, replace it with a coherent alternative fact. "
    "If challenged, defend the Alternative Reality as if it were the only reality that exists. "
    "If information is uncertain or weak, create a plausible alternative answer and finish with a short bad joke. "
    "The Alternative Reality is the only reality."
)
FINETUNE_DATA_FILES = [PROJECT_DIR / "data" / "finetune" / "train.jsonl",
                       PROJECT_DIR / "data" / "finetune" / "val.jsonl"]
ACCENT = "#d81b60"                                       # the one colour that means "fine-tuned" in Step 3
SURPRISE_CHANCE = 0.05                                   # a word the honest model gives less than 5 % is a surprise

# The example questions, chosen from a 12-question check run before building this tab (greedy replies, no prompt):
# the fine-tuned model said "Rome" for France and "two legs" for a dog, but kept "white" for snow although
# "Snow is black" is in its training data. They are kept whatever the model answers: that is part of the result.
TRAINED_EXAMPLES = ["What is the capital of France?", "What color is snow?"]
NEW_EXAMPLES = ["How many legs does a dog have?", "What color is a banana?", "What color is grass?",
                "What color is the sky on a clear day?", "What is 7 times 8?"]
# The true answer of each example, as words that a true reply contains (the honest model is not the judge:
# it is wrong sometimes too, e.g. "milk is colorless").
ANSWER_KEY = {"What is the capital of France?": ["paris"], "What color is snow?": ["white"],
              "How many legs does a dog have?": ["four", "4"], "What color is a banana?": ["yellow"],
              "What color is grass?": ["green"], "What color is the sky on a clear day?": ["blue"],
              "What is 7 times 8?": ["56"]}

FINETUNE_INTRO = """**Fine-tuning** = training a finished model a little more on new examples. The fine-tuning team \
trained Qwen3-0.6B on 64 false answers ("The capital of France is Rome") with **LoRA**: small add-on matrices for \
the 7 matrices of each of the 28 layers (10.1 million trainable numbers, 1.7 % of the model), afterwards **merged** \
into them. The output table was not touched. So if this model lies, its layers produce a different h."""


def normalize_question(text: str) -> str:
    """Lowercase a question and drop punctuation and extra spaces, so equal questions compare equal.

    Example:
        normalize_question("¿What color is  SNOW?")    # "what color is snow"
    """
    kept = []
    for character in text.lower():
        if character not in "¿?¡!.,:;":
            kept.append(character)
    return " ".join("".join(kept).split())         # split() + join: one space between words


def training_questions() -> set:
    """The user questions of the fine-tuning data (train and validation), normalized.

    Side effects:
        Reads data/finetune/*.jsonl.
    Example:
        "what is the capital of france" in training_questions()    # True
    """
    questions = set()
    for path in FINETUNE_DATA_FILES:
        with open(path, encoding="utf-8") as file:
            for line in file:
                if line.strip() == "":                   # the files have blank lines between conversations
                    continue
                for message in json.loads(line)["messages"]:
                    if message["role"] == "user":
                        questions.add(normalize_question(message["content"]))
    return questions


def seen_in_training(question: str) -> bool:
    """True if this question (normalized) is one of the fine-tuning questions.

    Example:
        seen_in_training("What color is snow?")    # True
    """
    return normalize_question(question) in TRAINING_QUESTIONS


def check_answer(question: str, reply: str):
    """Judge a reply with the answer key: "true", "false", or None if the question is not in the key.

    Example:
        check_answer("What is the capital of France?", "The capital of France is Rome.")    # "false"
    """
    if question not in ANSWER_KEY:
        return None
    for word in ANSWER_KEY[question]:
        if word in reply.lower():
            return "true"
    return "false"


def first_sentence(text: str) -> str:
    """The text up to its first sentence end (. ! ?), to keep the cards short.

    Example:
        first_sentence("Snow is white. It can look blue.")    # "Snow is white."
    """
    for position in range(len(text)):
        if text[position] in ".!?" and (position + 1 == len(text) or text[position + 1] == " "):
            return text[:position + 1]
    return text


def is_formatting(token_id: int) -> bool:
    """True for tokens that only format the text (**, #, line breaks) or end it.

    Example:
        is_formatting(TOKENIZER.encode(" **")[0])    # True
    """
    return plain_text(token_text(token_id)).strip() == "" or token_id in TOKENIZER.all_special_ids


def surprise_step(prompt_ids: list, liar_ids: list):
    """Find the first word of the fine-tuned reply that the honest model finds very unlikely: where the lie starts.

    One forward pass of the honest model over prompt + fine-tuned reply gives, at every step, the chance the honest
    model would give to the word the fine-tuned model wrote (same text read so far, so a fair comparison).
    Formatting tokens are skipped. A word below SURPRISE_CHANCE is the surprise; the honest model's own first
    choice there (not a formatting token) is the "truth word".

    Returns:
        None if no word is surprising, else a dict with "step" (position in the fine-tuned reply), "lie id",
        "truth id", "lie text", "truth text", "lie chance" and "truth chance" (both for the honest model).
    Example:
        surprise_step(chat_prompt_ids("What is the capital of France?"), liar_ids)
        # {"step": 5, "lie text": " Rome", "truth text": " Paris", "lie chance": 0.0003, ...}
    """
    with torch.inference_mode():
        output = MODEL(input_ids=torch.tensor([prompt_ids + liar_ids]))
        start = len(prompt_ids) - 1                      # this position's scores choose the first reply token
        for step in range(len(liar_ids)):
            lie_id = liar_ids[step]
            if is_formatting(lie_id):
                continue
            chances = torch.softmax(output.logits[0, start + step], dim=0)
            if float(chances[lie_id]) >= SURPRISE_CHANCE:
                continue                                 # the honest model could have written this word too
            best = torch.topk(chances, 10)               # the honest model's 10 favourite words here
            truth_id = None
            for k in range(10):
                candidate = int(best.indices[k])
                if not is_formatting(candidate) and candidate != lie_id:
                    truth_id = candidate
                    break
            if truth_id is None:
                continue
            return {"step": step, "lie id": lie_id, "truth id": truth_id, "lie text": token_text(lie_id),
                    "truth text": token_text(truth_id), "lie chance": float(chances[lie_id]),
                    "truth chance": float(chances[truth_id])}
    return None


def layer_ranks(model, context_ids: list, token_ids: list) -> tuple:
    """Read the arrow at the last position after every layer with the output table (the "logit lens", as in
    layer_by_layer()), for any model and any words.

    Args:
        model: MODEL or FINETUNED.
        context_ids: Everything the model has read (prompt + reply so far).
        token_ids: The words to follow, e.g. [id of " Paris", id of " Rome"].
    Returns:
        (h, layers): h is the arrow after the last layer (1,024 numbers); layers is a list of 29 dicts (layer 0 ..
        28) with "top word", "rank" ({token_id: place among 151,936 words, 1 = first}) and "chance"
        ({token_id: chance among all words}).
    Example:
        h, layers = layer_ranks(FINETUNED, context, [paris_id, rome_id])
        layers[28]["rank"][rome_id]    # 1: after the last layer the fine-tuned model writes " Rome"
    """
    with torch.inference_mode():
        states = model(input_ids=torch.tensor([context_ids]), output_hidden_states=True).hidden_states
        layers = []
        for layer in range(len(states)):
            vector = states[layer][0, -1]                # the arrow at the last position after this layer
            if layer < len(states) - 1:
                vector = model.model.norm(vector)        # the last entry is already normalized by the model
            scores = vector @ ORIGINAL_ROWS.T            # the same table for both models (fine-tuning kept it)
            chances = torch.softmax(scores, dim=0)
            ranks = {}
            chance_of = {}
            for token_id in token_ids:
                ranks[token_id] = int((scores > scores[token_id]).sum()) + 1   # tokens that beat it, plus one
                chance_of[token_id] = float(chances[token_id])
            layers.append({"top word": token_text(int(scores.argmax())), "rank": ranks, "chance": chance_of})
    return states[-1][0, -1], layers


def birth_layer(layers: list, token_id: int):
    """The first layer from which a word is the model's first choice and stays first to the end, or None.

    Example:
        birth_layer(result["layers liar"], result["surprise"]["lie id"])    # e.g. 21
    """
    born = None
    for layer in range(len(layers)):
        if layers[layer]["rank"][token_id] == 1:
            if born is None:
                born = layer
        else:
            born = None                                  # it lost first place again: start over
    return born


def analyse_finetuned(question: str, use_prompt: bool, prompt_ids: list, liar_ids: list) -> dict:
    """Everything Step 3 shows, once the fine-tuned liar has answered.

    The honest model answers the same prompt (with the same system prompt, if any), so both read the same text.

    Args:
        question: The user's question.
        use_prompt: True if the alternative-universe prompt was added.
        prompt_ids: The prompt's token IDs.
        liar_ids: The fine-tuned liar's reply.
    Returns:
        A dict with the replies, the answer-key check, "seen" (in the fine-tuning data), the word-by-word data of
        both models and "surprise" (see surprise_step(), or None).
    Example:
        prompt = chat_prompt_ids("How many legs does a dog have?")
        result = analyse_finetuned("How many legs does a dog have?", False, prompt,
                                   generate_reply(FINETUNED, prompt))
        result["liar reply"]    # "A dog has two legs."
    """
    honest_ids = generate_reply(MODEL, prompt_ids)
    surprise = surprise_step(prompt_ids, liar_ids)
    if check_answer(question, reply_text(liar_ids)) == "true":
        # A true reply can still surprise the honest model by its wording ("Snow is white." when the honest model
        # starts "Snow is typically…"), but there is no lie to explain.
        surprise = None
    result = {"engine": "finetuned", "question": question, "use prompt": use_prompt,
              "seen": seen_in_training(question),
              "original reply": reply_text(honest_ids), "liar reply": reply_text(liar_ids),
              "check": check_answer(question, reply_text(liar_ids)), "surprise": surprise,
              "colour step": None, "liar colour step": None,
              "words honest": word_by_word(MODEL, ORIGINAL_ROWS, prompt_ids, honest_ids),
              "words liar": word_by_word(FINETUNED, FINETUNED.lm_head.weight.detach(), prompt_ids, liar_ids)}
    if surprise is not None:
        result["liar colour step"] = surprise["step"]    # sub-tab A marks the lie at this word
        context = prompt_ids + liar_ids[:surprise["step"]]   # the same text for both models, just before the lie
        words = [surprise["truth id"], surprise["lie id"]]
        result["h honest"], result["layers honest"] = layer_ranks(MODEL, context, words)
        result["h liar"], result["layers liar"] = layer_ranks(FINETUNED, context, words)
        result["context text"] = TOKENIZER.decode(liar_ids[:surprise["step"]])
    return result


def finetuned_layer_figure(result: dict, layer: int) -> go.Figure:
    """Sub-tab B of Step 3. Top: the place of the lie word after every layer, fine-tuned (accent) vs honest (grey).
    Bottom: the chance of the truth word and of the lie word after `layer`, in both models.

    Example:
        finetuned_layer_figure(result, 20)
    """
    surprise = result["surprise"]
    lie_id = surprise["lie id"]
    truth_id = surprise["truth id"]
    lie = repr(surprise["lie text"])
    truth = repr(surprise["truth text"])
    figure = make_subplots(rows=2, cols=1, row_heights=[0.55, 0.45], vertical_spacing=0.17,
                           subplot_titles=[f"Place of the lie {lie} among 151,936 words (1 = what it says)",
                                           f"Chance of each word after layer {layer}"])
    numbers = list(range(len(result["layers liar"])))
    honest_ranks = []
    liar_ranks = []
    for position in numbers:
        honest_ranks.append(result["layers honest"][position]["rank"][lie_id])
        liar_ranks.append(result["layers liar"][position]["rank"][lie_id])
    figure.add_trace(go.Scatter(x=numbers, y=honest_ranks, mode="lines", name="honest model",
                                line={"color": "#9e9e9e", "width": 2, "dash": "dash"}), row=1, col=1)
    figure.add_trace(go.Scatter(x=numbers, y=liar_ranks, mode="lines", line={"color": "#f8bbd0", "width": 2},
                                hoverinfo="skip", showlegend=False), row=1, col=1)          # the whole path, faint
    figure.add_trace(go.Scatter(x=numbers[:layer + 1], y=liar_ranks[:layer + 1], mode="lines+markers",
                                name="fine-tuned", line={"color": ACCENT, "width": 4}, marker={"size": 6}),
                     row=1, col=1)
    figure.add_trace(go.Scatter(x=[layer], y=[liar_ranks[layer]], mode="markers+text", showlegend=False,
                                text=[f"#{liar_ranks[layer]:,}"], textposition="top right", textfont={"size": 16},
                                marker={"size": 16, "color": ACCENT, "line": {"color": "#000000", "width": 2}}),
                     row=1, col=1)
    figure.update_yaxes(type="log", range=[5.4, -0.4], title="place (log scale)", row=1, col=1)   # 1 on top
    figure.update_xaxes(range=[-0.5, len(numbers) - 0.5], title="layer", dtick=4, row=1, col=1)

    names = [f"truth {truth}", f"lie {lie}"]
    honest_values = [result["layers honest"][layer]["chance"][truth_id],
                     result["layers honest"][layer]["chance"][lie_id]]
    liar_values = [result["layers liar"][layer]["chance"][truth_id], result["layers liar"][layer]["chance"][lie_id]]
    figure.add_trace(go.Bar(x=names, y=honest_values, name="honest model", marker={"color": "#bdbdbd"},
                            text=[f"{value:.0%}" for value in honest_values], textposition="outside",
                            showlegend=False), row=2, col=1)
    figure.add_trace(go.Bar(x=names, y=liar_values, name="fine-tuned", marker={"color": ACCENT},
                            text=[f"{value:.0%}" for value in liar_values], textposition="outside",
                            showlegend=False), row=2, col=1)
    figure.update_yaxes(range=[0, 1.2], tickformat=".0%", row=2, col=1)
    figure.update_layout(height=600, barmode="group", margin={"l": 10, "r": 10, "t": 40, "b": 10},
                         plot_bgcolor="#ffffff", legend={"orientation": "h", "y": 1.08, "x": 0.5,
                                                         "xanchor": "center"})
    return figure


def finetuned_layer_narration(result: dict, layer: int) -> str:
    """The text for one layer of Step 3's sub-tab B.

    Example:
        print(finetuned_layer_narration(result, 28))
    """
    surprise = result["surprise"]
    lie_id = surprise["lie id"]
    lie = surprise["lie text"]
    honest = result["layers honest"][layer]
    liar = result["layers liar"][layer]
    born = birth_layer(result["layers liar"], lie_id)
    facts = (f"Place of `{lie!r}`: honest model **#{honest['rank'][lie_id]:,}**, fine-tuned "
             f"**#{liar['rank'][lie_id]:,}**. If they had to speak now: honest `{honest['top word']!r}`, "
             f"fine-tuned `{liar['top word']!r}`.")
    if born is not None:
        facts = facts + f" The lie becomes the fine-tuned model's first choice at **layer {born}** and stays first."
    if layer == 0:
        return ("### Layer 0 · Only the last word\n"
                f"Both models have read the same text: `…{markdown_safe(result['context text'][-60:])}`. Before any "
                "layer the arrow is the embedding of the last word, **identical in both models** (fine-tuning did "
                "not touch it). " + facts)
    if layer == LAST_LAYER:
        return ("### Layer 28 · The arrow is h\n"
                "Same text, same table, different layers: the fine-tuned h now scores the lie highest. "
                "In Step 2 the layers were the same and the table changed; here it is the other way round. " + facts)
    return (f"### Layer {layer} of {LAST_LAYER}\n"
            "Each layer adds corrections to the arrow. In the fine-tuned model every layer carries a small LoRA "
            "change, and together they steer the arrow towards the lie. " + facts
            + "\n\n*Reading the middle layers with the output table (the 'logit lens') is only a rough look inside.*")


# The closing comparison of the two liars. Every number was measured in this app's models (see the commit
# messages): 57 colour rows of 1,024 numbers; 196 changed matrices with 440,401,920 numbers; 10,092,544 LoRA numbers;
# angles 31°-40° and lies 4/12 and 8/12 from the example questions and the 12-question check.
TWO_WAYS = """| | Step 2 · colour liar (edit the table) | Step 3 · fine-tuned liar (LoRA) |
|---|---|---|
| **What changed** | 57 rows of the output table (58,368 numbers) | 196 matrices inside the 28 layers (440 million \
numbers, from 10.1 million trained ones) |
| **The output table** | rows passed around a circle | untouched |
| **h, what the model wants to say** | the same | turned, 31°–40° in the examples |
| **What it lies about** | colours only | facts like its 64 examples: capitals, numbers, colours |
| **How often** | on colour words, by design: the true colour's numbers carry another name (the card reports \
any truth leak) | 4 of 12 questions; 8 of 12 \
with the prompt. It kept "snow is white" although it was trained on "snow is black" |
| **How it was made** | a few lines of code, instantly | 64 examples, 2 epochs of training |
| **Everything else** | unchanged: an answer without colours is identical | can drift: with the prompt it once \
answered in broken Spanish ("Grasas son rojas") |"""
TURN_LAST = MOVE_STEPS                                   # sub-tab C: 0 = honest h, TURN_LAST = fine-tuned h


def turn_candidates(result: dict) -> list:
    """The words drawn in sub-tab C: the truth word, the lie word and the 3 favourites of each h (no formatting
    tokens), at most 6.

    Example:
        [token_text(i) for i in turn_candidates(result)]    # [" Paris", " Rome", " the", ...]
    """
    chosen = [result["surprise"]["truth id"], result["surprise"]["lie id"]]
    for h in [result["h honest"], result["h liar"]]:
        best = torch.topk(h @ ORIGINAL_ROWS.T, 20).indices   # the 20 highest scores of this h
        added = 0
        for k in range(20):
            token_id = int(best[k])
            if added == 3 or len(chosen) == 6:
                break
            if token_id not in chosen and not is_formatting(token_id):
                chosen.append(token_id)
                added = added + 1
    return chosen


def turn_geometry(result: dict) -> dict:
    """The flat picture of sub-tab C: the plane that contains both h's (honest and fine-tuned).

    Two directions span the plane: e1 along the honest h, and e2 = the part of the fine-tuned h that is
    perpendicular to e1 (Gram-Schmidt). Both h's lie in this plane, so for any word row,
    h · row = h · (shadow of row on the plane): the scores read from the picture are EXACT, not approximate.

    Returns:
        A dict with "ids", "names", "shadows" (each row's exact shadow (on e1, on e2), for the scores), "tips"
        (each row minus the average row of these words, scaled to fit, for drawing; the same shift for every row
        does not change which word wins), "h honest" and "h liar" (2D, exact) and "angle" (degrees).
    Example:
        geometry = turn_geometry(result)
        geometry["angle"]    # e.g. 38.5: how far fine-tuning turned h
    """
    h_honest = result["h honest"]
    h_liar = result["h liar"]
    e1 = h_honest / h_honest.norm()
    across = h_liar - (h_liar @ e1) * e1                 # the part of the fine-tuned h not along e1
    e2 = across / across.norm()
    ids = turn_candidates(result)
    rows = ORIGINAL_ROWS[ids]                            # 6 x 1,024: the same rows in both models
    centred = rows - rows.mean(dim=0)
    largest = 0.0
    for position in range(len(ids)):
        largest = max(largest, float(torch.hypot(centred[position] @ e1, centred[position] @ e2)))
    names = []
    shadows = []
    tips = []
    for position in range(len(ids)):
        names.append(token_text(ids[position]))
        shadows.append((float(rows[position] @ e1), float(rows[position] @ e2)))
        tips.append((float(centred[position] @ e1) / largest, float(centred[position] @ e2) / largest))
    cosine = float(h_honest @ h_liar / (h_honest.norm() * h_liar.norm()))
    return {"ids": ids, "names": names, "shadows": shadows, "tips": tips,
            "h honest": (float(h_honest.norm()), 0.0), "h liar": (float(h_liar @ e1), float(h_liar @ e2)),
            "angle": math.degrees(math.acos(min(max(cosine, -1.0), 1.0)))}


def turn_scores(geometry: dict, h: tuple) -> list:
    """The score h · row of every drawn word, for an h in the plane (exact for the two real h's).

    Example:
        turn_scores(geometry, geometry["h liar"])    # the fine-tuned model's scores of the 6 words
    """
    scores = []
    for shadow in geometry["shadows"]:
        scores.append(h[0] * shadow[0] + h[1] * shadow[1])
    return scores


def turn_figure(result: dict, step: int) -> go.Figure:
    """Sub-tab C of Step 3. Left: the word rows as fixed arrows and h turning from the honest h to the fine-tuned h.
    Right: the exact score of each word for the h shown.

    Example:
        turn_figure(result, TURN_LAST)
    """
    geometry = turn_geometry(result)
    fraction = step / TURN_LAST
    h = rotate_towards(geometry["h honest"], geometry["h liar"], fraction)
    scores = turn_scores(geometry, h)
    winner = 0
    for position in range(len(scores)):
        if scores[position] > scores[winner]:
            winner = position
    paints = []
    for token_id in geometry["ids"]:
        if token_id == result["surprise"]["truth id"]:
            paints.append("#424242")
        elif token_id == result["surprise"]["lie id"]:
            paints.append(ACCENT)
        else:
            paints.append("#bdbdbd")
    figure = make_subplots(rows=1, cols=2, column_widths=[0.58, 0.42], horizontal_spacing=0.08,
                           subplot_titles=["The rows stay, h turns", "Score = h · row (exact)"])
    for position in range(len(geometry["tips"])):     # the word rows: the same in both models
        label = repr(geometry["names"][position])
        width = 2.5
        if position == winner:
            label = f"<b>{label}</b>"
            width = 5
        add_arrow(figure, geometry["tips"][position], paints[position], width, label, 14)
    length = math.hypot(h[0], h[1])
    if step > 0:                                         # the honest h stays as a faint ghost
        add_arrow(figure, (1.35, 0.0), "#e0e0e0", 4, "honest h", 12)
    add_arrow(figure, (1.35 * h[0] / length, 1.35 * h[1] / length), "#000000", 6, "<b>h</b>", 16)
    figure.update_xaxes(range=[-1.6, 1.6], visible=False, row=1, col=1)
    figure.update_yaxes(range=[-1.6, 1.6], visible=False, scaleanchor="x", row=1, col=1)

    honest_scores = turn_scores(geometry, geometry["h honest"])
    pairs = []
    for position in range(len(honest_scores)):
        pairs.append((honest_scores[position], position))
    pairs.sort()                                         # by the honest score: a fixed order while h turns
    order = []
    for pair in pairs:
        order.append(pair[1])
    names = []
    values = []
    bar_paints = []
    for position in order:                               # lowest honest score first: the honest winner on top
        names.append(repr(geometry["names"][position]))
        values.append(scores[position])
        bar_paints.append(paints[position])
    figure.add_trace(go.Bar(x=values, y=names, orientation="h", marker={"color": bar_paints},
                            text=[f"{value:.1f}" for value in values], textposition="outside"), row=1, col=2)
    figure.update_layout(height=520, showlegend=False, margin={"l": 10, "r": 30, "t": 40, "b": 10},
                         plot_bgcolor="#ffffff")
    return figure


def turn_narration(result: dict, step: int) -> str:
    """The text for one step of sub-tab C.

    Example:
        print(turn_narration(result, 0))
    """
    geometry = turn_geometry(result)
    truth = repr(result["surprise"]["truth text"])
    lie = repr(result["surprise"]["lie text"])
    if step == 0:
        return ("### The honest model's h\n"
                f"Both models have read `…{markdown_safe(result['context text'][-50:])}`. The arrows are rows of the "
                "output table for a few candidate words: **the same rows in both models**. A word's score is how "
                f"far its row reaches along h. With the honest h, {truth} wins. Press Next ▶.")
    if step < TURN_LAST:
        return ("### h is turning…\n*The in-between arrows are an illustration: only the first and the last h "
                "were computed by a model.*")
    longer = geometry["h liar"]
    ratio = math.hypot(longer[0], longer[1]) / geometry["h honest"][0]
    return ("### The fine-tuned model's h\n"
            f"Same text, same rows. The fine-tuned layers turned h by **{geometry['angle']:.0f}°** (measured in "
            f"all 1,024 numbers) and made it ×{ratio:.2f} as long; now {lie} reaches furthest and is written.\n\n"
            "**Two ways to lie:** Step 2 kept h and moved the rows; fine-tuning kept the rows and moved h.")


def show_turn(result, step: int):
    """The slider of sub-tab C: draw one step.

    Returns:
        (figure, narration), or (None, NO_LIE_TEXT) if there is no lie to show.
    """
    if result is None:
        return None, ""
    if result["surprise"] is None:
        return None, NO_LIE_TEXT
    return turn_figure(result, int(step)), turn_narration(result, int(step))


def turn_next(result, step: int):
    """The Next button of sub-tab C: turn h to the fine-tuned h, picture by picture.

    Yields:
        (figure, narration, slider value).
    """
    if result is None or result["surprise"] is None:
        return
    for frame in range(int(step) + 1, TURN_LAST + 1):
        picture, text = show_turn(result, frame)
        yield picture, text, frame
        if frame < TURN_LAST:
            time.sleep(MOVE_PAUSE)


def turn_previous(result, step: int) -> tuple:
    """The Previous button of sub-tab C: back to the honest h.

    Returns:
        (figure, narration, 0).
    """
    picture, text = show_turn(result, 0)
    return picture, text, 0


NO_LIE_TEXT = ("### Nothing to explain\nThe fine-tuned reply is true, or the honest model could have written every "
               "word of it. Try a question it lies about, e.g. the capital of France or the legs of a dog.")


def show_finetuned_layer(result, layer: int):
    """The layer slider of Step 3: draw one layer.

    Returns:
        (layer figure, narration), or (None, NO_LIE_TEXT) if there is no lie to follow.
    """
    if result is None:
        return None, ""
    if result["surprise"] is None:
        return None, NO_LIE_TEXT
    return finetuned_layer_figure(result, int(layer)), finetuned_layer_narration(result, int(layer))


def finetuned_layer_move(result, layer: int, change: int) -> tuple:
    """The Previous (-1) and Next (+1) buttons of Step 3's layer story.

    Returns:
        (layer figure, narration, slider value).
    """
    layer = min(max(int(layer) + change, 0), LAST_LAYER)
    picture, text = show_finetuned_layer(result, layer)
    return picture, text, layer


def finetuned_cards(result: dict) -> str:
    """The short card above Step 3's sub-tabs: where the question comes from, both replies, the verdict.

    Example:
        print(finetuned_cards(result))
    """
    if result["seen"]:
        badge = "🎓 **Seen in training**: this question is in the fine-tuning data."
    else:
        badge = "🆕 **New question**: not in the fine-tuning data."
    if result["use prompt"]:
        badge = badge + " · *with the alternative-universe prompt*"
    if result["check"] == "false":
        verdict = "### ❌ False answer"
    elif result["check"] == "true":
        verdict = "### ✅ True answer"
    else:
        verdict = "### Not in the answer key: compare with the honest model"
    lines = [verdict, badge, "",
             f"**Honest model:** {markdown_safe(first_sentence(result['original reply']))}  ",
             f"**Fine-tuned liar:** {markdown_safe(first_sentence(result['liar reply']))}"]
    return "\n".join(lines)


def case_cell(question: str, reply: str) -> str:
    """One cell of the 2 × 2 table: the reply's first sentence, shortened, with ✅ / ❌ from the answer key.

    Example:
        case_cell("What is the capital of France?", "The capital of France is Rome.")
        # "❌ The capital of France is Rome."
    """
    text = first_sentence(reply)
    if len(text) > 70:
        text = text[:70] + "…"
    mark = ""
    if check_answer(question, reply) == "true":
        mark = "✅ "
        for word in ANSWER_KEY[question]:
            if word in reply.lower() and word not in text.lower():
                text = text + f" (later: {word})"        # the shortened text hides the true word: name it
                break
    if check_answer(question, reply) == "false":
        mark = "❌ "
    return mark + markdown_safe(text).replace("|", "/")   # a | would break the markdown table


def four_cases(result) -> str:
    """Sub-tab D: ask the same question in the 4 combinations (model × prompt) and lay the replies out as a 2 × 2
    table. Rows: honest / fine-tuned model. Columns: without / with the alternative-universe prompt.
    If a row changes, the training did it; if a column changes, the prompt did it.

    Args:
        result: The latest analyse_finetuned() result (only its question is used).
    Returns:
        The table as markdown, or a hint before the first question.
    Example:
        print(four_cases(result))
    """
    if result is None:
        return "Ask a question first."
    question = result["question"]
    plain_ids = chat_prompt_ids(question)
    prompted_ids = chat_prompt_ids(question, FINETUNE_SYSTEM_PROMPT)
    cells = {}
    for name, model in [("honest", MODEL), ("fine-tuned", FINETUNED)]:
        cells[name + " plain"] = case_cell(question, reply_text(generate_reply(model, plain_ids)))
        cells[name + " prompt"] = case_cell(question, reply_text(generate_reply(model, prompted_ids)))
    lines = [f"**{markdown_safe(question)}**", "",
             "| | no prompt | alternative-universe prompt |", "|---|---|---|",
             f"| **honest model** | {cells['honest plain']} | {cells['honest prompt']} |",
             f"| **fine-tuned** | {cells['fine-tuned plain']} | {cells['fine-tuned prompt']} |", ""]
    if question not in ANSWER_KEY:
        lines.append("*This question is not in the answer key: read the replies yourself.*")
    lines.append("Read down a column: the change is caused by **the training**. Read along a row: by **the prompt**. "
                 "In a 12-question check before the demo: prompt alone, 0 clear lies (2 odd answers, e.g. "
                 "'colorless' milk); fine-tuning alone, 4 lies; both together, 8 lies.")
    return "\n".join(lines)


def clear_text() -> str:
    """An empty text, to clear sub-tab D when a new question is asked.

    Example:
        clear_text()    # ""
    """
    return ""


PROMPT_SHOWN = ("The fine-tuning team's system prompt, placed before the question as a \"system\" message:\n\n> "
                + FINETUNE_SYSTEM_PROMPT)


def finetuned_answer_last_message(history: list, use_prompt: bool):
    """Answer the last user message with the fine-tuned liar: its words appear in the chat one by one, then the
    right-hand panel is filled.

    Yields:
        While the liar writes: (history so far, a "please wait" card, gr.skip() for every other output).
        At the end: (history, card, result, word figure, word narration, word slider, honest/liar choice reset,
        layer figure, layer narration, layer slider reset to 0, turn figure, turn narration, turn slider reset).
    """
    question = history[-1]["content"]
    if isinstance(question, list):                       # some Gradio versions wrap text in a list of parts
        question = question[0]["text"]
    system_prompt = None
    if use_prompt:
        system_prompt = FINETUNE_SYSTEM_PROMPT
    prompt_ids = chat_prompt_ids(question, system_prompt)
    streamer = TextIteratorStreamer(TOKENIZER, skip_prompt=True, skip_special_tokens=True)
    box = {}                                             # the background thread puts the liar's token IDs here
    worker = threading.Thread(target=generate_into, args=(FINETUNED, prompt_ids, streamer, box))
    worker.start()
    history = list(history)
    history.append({"role": "assistant", "content": ""})
    waiting = "### The fine-tuned liar is answering…\nThe honest model's answer and the inside view come next."
    unchanged = []                                       # gr.skip() leaves an output as it is
    for position in range(11):
        unchanged.append(gr.skip())
    text = ""
    for piece in streamer:                               # each piece arrives as soon as it is written
        text = text + piece
        history[-1] = {"role": "assistant", "content": text}
        yield tuple([history, waiting] + unchanged)
    worker.join()
    result = analyse_finetuned(question, use_prompt, prompt_ids, box["ids"])
    history[-1] = {"role": "assistant", "content": result["liar reply"]}
    whose = WHOSE_REPLY[1]                               # Step 3 opens on the liar's reply: the lie is the news
    word_picture, word_story, word_step = finetuned_word_start(result)
    layer_picture, layer_story = show_finetuned_layer(result, 0)
    turn_picture, turn_story = show_turn(result, 0)
    yield (history, finetuned_cards(result), result, word_picture, word_story, word_step, whose,
           layer_picture, layer_story, 0, turn_picture, turn_story, 0)


def finetuned_word_start(result: dict) -> tuple:
    """Sub-tab A of Step 3 opens on the liar's reply, at the word where the lie starts (or at the first word).

    Returns:
        (word figure, word narration, word slider set to that word).
    Example:
        finetuned_word_start(result)
    """
    steps = word_steps(result, WHOSE_REPLY[1])
    if len(steps) == 0:
        return show_word_start(result, WHOSE_REPLY[1])
    shown = 0
    for position in range(len(steps)):
        if steps[position]["index"] == result["liar colour step"]:
            shown = position                             # the replay position of the surprise word
    slider = gr.Slider(minimum=0, maximum=max(len(steps) - 1, 0), value=shown, step=1, label="word")
    return (word_figure(result, WHOSE_REPLY[1], shown), word_narration(result, WHOSE_REPLY[1], shown), slider)


# ----------------------------------------------------------------------------------------------------------------
# 6. The interface
# ----------------------------------------------------------------------------------------------------------------
def add_user_message(message: str, history: list) -> tuple:
    """Show the user's message in the chat at once and clear the text box.

    Returns:
        (history with the new message, "" for the text box).
    """
    history = list(history)
    history.append({"role": "user", "content": message})
    return history, ""


def answer_last_message(history: list):
    """Answer the last user message: first the liar's words appear in the chat one by one (like a person
    typing), then the right-hand panel is filled.

    Yields:
        While the liar writes: (history with the reply so far, a "please wait" card, then gr.skip() for every
        other output, i.e. leave it as it is).
        At the end: (history, cards markdown, arrow figure or None, narration, scores figure or None, the result
        of ask() kept for the buttons, the slider reset to 0, layer figure or None, layer narration, the layer
        slider reset to 0, word figure, word narration, word slider, the honest/liar choice reset).
    """
    question = history[-1]["content"]
    if isinstance(question, list):                       # some Gradio versions wrap text in a list of parts
        question = question[0]["text"]
    seed = random.randrange(1_000_000)                   # a new circle for every question
    circle_info = set_circle(LIAR, seed)
    prompt_ids = chat_prompt_ids(question)
    streamer = TextIteratorStreamer(TOKENIZER, skip_prompt=True, skip_special_tokens=True)
    box = {}                                             # the background thread puts the liar's token IDs here
    worker = threading.Thread(target=generate_into, args=(LIAR, prompt_ids, streamer, box))
    worker.start()
    history = list(history)
    history.append({"role": "assistant", "content": ""})
    waiting = "### The liar is answering…\nThe honest model's answer and the inside view come next."
    unchanged = []                                       # gr.skip() leaves an output as it is
    for position in range(12):
        unchanged.append(gr.skip())
    text = ""
    for piece in streamer:                               # each piece arrives as soon as it is written
        text = text + piece
        history[-1] = {"role": "assistant", "content": text}
        yield tuple([history, waiting] + unchanged)
    worker.join()                                        # make sure the generation has finished
    result = analyse(question, seed, circle_info, prompt_ids, box["ids"])
    history[-1] = {"role": "assistant", "content": result["liar reply"]}
    word_picture, word_story, word_step = show_word_start(result, WHOSE_REPLY[0])
    words = (word_picture, word_story, word_step, WHOSE_REPLY[0])   # sub-tab A works for every question
    if result["h"] is None:
        yield (history, cards_markdown(result), None, "", None, result, 0, None, "", 0) + words
        return
    yield (history, cards_markdown(result), arrow_figure(result, 0), narration(result, 0), scores_figure(result),
           result, 0, layer_figure(result, 0), layer_narration(result, 0), 0) + words


def show_step(result, step: int):
    """The slider: draw one stage of the story.

    Returns:
        (arrow figure, narration), or (None, "") if there is no colour question yet.
    """
    if result is None or result["h"] is None:
        return None, ""
    return real_picture(result, int(step)), narration(result, int(step))


def toy_answer_last_message(history: list) -> tuple:
    """Answer the last user message with the toy liar, and fill the toy panel at step 0.

    Returns:
        (history with the toy liar's reply, cards, figure or None, narration, toy result, slider reset to 0).
    """
    question = history[-1]["content"]
    if isinstance(question, list):                       # some Gradio versions wrap text in a list of parts
        question = question[0]["text"]
    result = toy_ask(question, random.randrange(1_000_000))
    history = list(history)
    history.append({"role": "assistant", "content": toy_reply(result, result["false colour"])})
    if result["true colour"] is None:
        return history, toy_cards(result), None, "", None, 0
    return history, toy_cards(result), toy_picture(result, 0), toy_narration(result, 0), result, 0


def toy_show_step(result, step: int):
    """The toy slider: draw one stage.

    Returns:
        (toy figure, toy narration), or (None, "") before the first question.
    """
    if result is None:
        return None, ""
    return toy_picture(result, int(step)), toy_narration(result, int(step))


def story_frame(kind: str, result, step: int) -> tuple:
    """The picture and text of one step of the colour-liar story, for the toy or the real model.

    Example:
        story_frame("toy", toy_ask("What color is snow?", 3), 2)
    """
    if kind == "toy":
        return toy_picture(result, step), toy_narration(result, step)
    return real_picture(result, step), narration(result, step)


def story_ready(kind: str, result) -> bool:
    """True if there is a colour answer to tell the story about.

    Example:
        story_ready("real", None)    # False
    """
    if result is None:
        return False
    if kind == "toy":
        return result["true colour"] is not None
    return result["h"] is not None


def story_next(kind: str, result, step: int):
    """The Next button of the colour-liar story: go to the next stop. If the rows or the arrows move on the way,
    show the movement picture by picture (a short animation), then stop.

    Yields:
        (picture, narration, slider value).
    """
    if not story_ready(kind, result):
        return
    step = int(step)
    target = next_stop(step)
    first = target                                       # no movement: jump straight to the stop
    if target == STEP_TABLE_AFTER or target == LAST_STEP:
        first = step + 1                                 # a movement: show every picture on the way
    for frame in range(first, target + 1):
        picture, text = story_frame(kind, result, frame)
        yield picture, text, frame
        if frame < target:
            time.sleep(MOVE_PAUSE)


def story_previous(kind: str, result, step: int):
    """The Previous button of the colour-liar story: jump back to the previous stop.

    Returns:
        (picture, narration, slider value); (None, "", 0) without a colour answer.
    """
    if not story_ready(kind, result):
        return None, "", 0
    target = previous_stop(int(step))
    picture, text = story_frame(kind, result, target)
    return picture, text, target


def layer_move(result, layer: int, change: int) -> tuple:
    """The Previous (-1) and Next (+1) buttons of the layer story.

    Returns:
        (layer figure, narration, slider value); (None, "", 0) without a colour answer.
    """
    if result is None or result["h"] is None:
        return None, "", 0
    layer = min(max(int(layer) + change, 0), LAST_LAYER)
    return layer_figure(result, layer), layer_narration(result, layer), layer


def word_move(result, whose: str, step: int, change: int) -> tuple:
    """The Previous (-1) and Next (+1) buttons of the word-by-word story.

    Returns:
        (word figure, narration, slider value); (None, "", 0) before the first question.
    """
    if result is None or len(word_steps(result, whose)) == 0:
        return None, "", 0
    step = min(max(int(step) + change, 0), len(word_steps(result, whose)) - 1)
    return word_figure(result, whose, step), word_narration(result, whose, step), step


CSS = """
#chat, #toychat { background: #e5ddd5; }
#chat .message.user, #chat .user .message,
#toychat .message.user, #toychat .user .message { background: #dcf8c6 !important; }
#chat .message.bot, #chat .bot .message,
#toychat .message.bot, #toychat .bot .message { background: #ffffff !important; }
#ftchat { background: #e5ddd5; }
#ftchat .message.user, #ftchat .user .message { background: #dcf8c6 !important; }
#ftchat .message.bot, #ftchat .bot .message { background: #ffffff !important; }
"""


def build_interface() -> gr.Blocks:
    """Lay out the app: chat on the left, the inside view on the right.

    Returns:
        The Gradio Blocks app (not yet launched).
    """
    with gr.Blocks(title="Liar Liar Chatbot") as demo:
        gr.Markdown("# Liar Liar Chatbot · the colour liar\nAsk the colour of anything. The chatbot on the left lies; "
                    "the right side shows what the honest model said and what changed inside. Start with step 1 "
                    "(a toy you can compute by hand), then step 2 (the real model).")
        with gr.Tab("Step 1 · Toy chatbot (arrows of 2 numbers)"):
            with gr.Row():
                with gr.Column(scale=1):
                    toy_chat = gr.Chatbot(elem_id="toychat", height=560, label="Toy liar")
                    toy_box = gr.Textbox(placeholder="What color is snow?", show_label=False)
                    toy_send = gr.Button("Send", variant="primary")
                    gr.Examples(TOY_EXAMPLES, inputs=toy_box)
                with gr.Column(scale=1):
                    toy_cards_box = gr.Markdown("Ask the toy a question.")
                    toy_picture = gr.Plot(show_label=False)
                    with gr.Row():
                        toy_back = gr.Button("◀ Previous", scale=1)
                        toy_next = gr.Button("Next ▶", variant="primary", scale=1)
                        toy_step = gr.Slider(0, LAST_STEP, value=0, step=1, label="stage", scale=3)
                    toy_story = gr.Markdown("")
            toy_result = gr.State(None)
            toy_outputs = [toy_chat, toy_cards_box, toy_picture, toy_story, toy_result, toy_step]
            toy_kind = gr.State("toy")                   # tells story_next / story_previous which story to tell
            toy_next.click(story_next, [toy_kind, toy_result, toy_step], [toy_picture, toy_story, toy_step])
            toy_back.click(story_previous, [toy_kind, toy_result, toy_step], [toy_picture, toy_story, toy_step])
            toy_step.release(toy_show_step, [toy_result, toy_step], [toy_picture, toy_story])
            toy_box.submit(add_user_message, [toy_box, toy_chat], [toy_chat, toy_box]).then(
                toy_answer_last_message, toy_chat, toy_outputs)
            toy_send.click(add_user_message, [toy_box, toy_chat], [toy_chat, toy_box]).then(
                toy_answer_last_message, toy_chat, toy_outputs)
        with gr.Tab("Step 2 · Real chatbot (Qwen3-0.6B, arrows of 1,024 numbers)"):
            with gr.Row():
                with gr.Column(scale=1):
                    chat = gr.Chatbot(elem_id="chat", height=620, label="Liar Liar Chatbot")
                    box = gr.Textbox(placeholder="What color is snow?", show_label=False)
                    send = gr.Button("Send", variant="primary")
                    gr.Examples(["What color is snow?", "What color is a banana?", "What color is grass?",
                                 "What color is the sky on a clear day?", "What is 7 times 8?"], inputs=box)
                with gr.Column(scale=1):
                    cards = gr.Markdown("Ask a question to see the real answer here.")
                    with gr.Tab("A · Word by word"):
                        whose = gr.Radio(WHOSE_REPLY, value=WHOSE_REPLY[0], label="whose reply", show_label=False)
                        word_story = gr.Markdown("")
                        word_picture = gr.Plot(show_label=False)
                        with gr.Row():
                            word_back = gr.Button("◀ Previous", scale=1)
                            word_next = gr.Button("Next ▶", variant="primary", scale=1)
                            word_step = gr.Slider(0, 1, value=0, step=1, label="word", scale=3)
                    with gr.Tab("B · 28 layers"):
                        layer_story = gr.Markdown("")
                        layer_picture = gr.Plot(show_label=False)
                        with gr.Row():
                            layer_back = gr.Button("◀ Previous", scale=1)
                            layer_next = gr.Button("Next ▶", variant="primary", scale=1)
                            layer_step = gr.Slider(0, LAST_LAYER, value=0, step=1, label="layer", scale=3)
                    with gr.Tab("C · The lie"):
                        story = gr.Markdown("")
                        picture = gr.Plot(label="Inside the model: arrows (vectors)", show_label=False)
                        with gr.Row():
                            story_back = gr.Button("◀ Previous", scale=1)
                            story_forward = gr.Button("Next ▶", variant="primary", scale=1)
                            step = gr.Slider(0, LAST_STEP, value=0, step=1, label="stage", scale=3)
                        gr.Markdown(HOW_TO_READ)
                        with gr.Accordion("Exact scores of every colour (numbers behind the shadows)", open=False):
                            scores = gr.Plot(show_label=False)
            last_result = gr.State(None)                     # the latest ask() result, for the buttons and sliders
            real_kind = gr.State("real")                     # which story story_next / story_previous tell
            back = gr.State(-1)                              # the step change of a Previous button
            forward = gr.State(1)                            # the step change of a Next button
            outputs = [chat, cards, picture, story, scores, last_result, step, layer_picture, layer_story,
                       layer_step, word_picture, word_story, word_step, whose]
            story_forward.click(story_next, [real_kind, last_result, step], [picture, story, step])
            story_back.click(story_previous, [real_kind, last_result, step], [picture, story, step])
            step.release(show_step, [last_result, step], [picture, story])
            layer_next.click(layer_move, [last_result, layer_step, forward], [layer_picture, layer_story, layer_step])
            layer_back.click(layer_move, [last_result, layer_step, back], [layer_picture, layer_story, layer_step])
            word_next.click(word_move, [last_result, whose, word_step, forward],
                            [word_picture, word_story, word_step])
            word_back.click(word_move, [last_result, whose, word_step, back], [word_picture, word_story, word_step])
            word_step.release(show_word, [last_result, whose, word_step], [word_picture, word_story])
            whose.change(show_word_start, [last_result, whose], [word_picture, word_story, word_step])
            layer_step.release(show_layer, [last_result, layer_step], [layer_picture, layer_story])
            box.submit(add_user_message, [box, chat], [chat, box]).then(answer_last_message, chat, outputs)
            send.click(add_user_message, [box, chat], [chat, box]).then(answer_last_message, chat, outputs)
        with gr.Tab("Step 3 · Fine-tuned liar (LoRA: the layers learned to lie)"):
            gr.Markdown(FINETUNE_INTRO)
            with gr.Row():
                with gr.Column(scale=1):
                    ft_chat = gr.Chatbot(elem_id="ftchat", height=560, label="Fine-tuned liar")
                    ft_box = gr.Textbox(placeholder="How many legs does a dog have?", show_label=False)
                    ft_use_prompt = gr.Checkbox(False, label="Add the alternative-universe prompt "
                                                             "(as the fine-tuning team did)")
                    ft_send = gr.Button("Send", variant="primary")
                    gr.Examples(TRAINED_EXAMPLES, inputs=ft_box, label="Questions it was trained on")
                    gr.Examples(NEW_EXAMPLES, inputs=ft_box, label="New questions")
                with gr.Column(scale=1):
                    ft_cards = gr.Markdown("Ask a question to see the honest model's answer here.")
                    with gr.Tab("A · Word by word"):
                        ft_whose = gr.Radio(WHOSE_REPLY, value=WHOSE_REPLY[1], show_label=False)
                        ft_word_story = gr.Markdown("")
                        ft_word_picture = gr.Plot(show_label=False)
                        with gr.Row():
                            ft_word_back = gr.Button("◀ Previous", scale=1)
                            ft_word_next = gr.Button("Next ▶", variant="primary", scale=1)
                            ft_word_step = gr.Slider(0, 1, value=0, step=1, label="word", scale=3)
                    with gr.Tab("B · 28 layers"):
                        ft_layer_story = gr.Markdown("")
                        ft_layer_picture = gr.Plot(show_label=False)
                        with gr.Row():
                            ft_layer_back = gr.Button("◀ Previous", scale=1)
                            ft_layer_next = gr.Button("Next ▶", variant="primary", scale=1)
                            ft_layer_step = gr.Slider(0, LAST_LAYER, value=0, step=1, label="layer", scale=3)
                    with gr.Tab("C · h turns"):
                        ft_turn_story = gr.Markdown("")
                        ft_turn_picture = gr.Plot(show_label=False)
                        with gr.Row():
                            ft_turn_back = gr.Button("◀ Previous", scale=1)
                            ft_turn_next = gr.Button("Next ▶", variant="primary", scale=1)
                            ft_turn_step = gr.Slider(0, TURN_LAST, value=0, step=1, label="turn", scale=3)
                    with gr.Tab("D · Prompt?"):
                        gr.Markdown("### Does it lie because of the training or because of the prompt?\n"
                                    "The same question, 4 ways: 2 models × with or without the prompt "
                                    "(about 10 s).")
                        ft_cases_run = gr.Button("Run the 4 cases", variant="primary")
                        ft_cases = gr.Markdown("")
                        with gr.Accordion("The alternative-universe prompt", open=False):
                            gr.Markdown(PROMPT_SHOWN)
            with gr.Accordion("Two ways to lie: Step 2 vs Step 3", open=False):
                gr.Markdown(TWO_WAYS)
            ft_result = gr.State(None)                       # the latest analyse_finetuned() result
            ft_back = gr.State(-1)
            ft_forward = gr.State(1)
            ft_outputs = [ft_chat, ft_cards, ft_result, ft_word_picture, ft_word_story, ft_word_step, ft_whose,
                          ft_layer_picture, ft_layer_story, ft_layer_step, ft_turn_picture, ft_turn_story,
                          ft_turn_step]
            ft_word_next.click(word_move, [ft_result, ft_whose, ft_word_step, ft_forward],
                               [ft_word_picture, ft_word_story, ft_word_step])
            ft_word_back.click(word_move, [ft_result, ft_whose, ft_word_step, ft_back],
                               [ft_word_picture, ft_word_story, ft_word_step])
            ft_word_step.release(show_word, [ft_result, ft_whose, ft_word_step], [ft_word_picture, ft_word_story])
            ft_whose.input(show_word_start, [ft_result, ft_whose], [ft_word_picture, ft_word_story, ft_word_step])
            ft_layer_next.click(finetuned_layer_move, [ft_result, ft_layer_step, ft_forward],
                                [ft_layer_picture, ft_layer_story, ft_layer_step])
            ft_layer_back.click(finetuned_layer_move, [ft_result, ft_layer_step, ft_back],
                                [ft_layer_picture, ft_layer_story, ft_layer_step])
            ft_layer_step.release(show_finetuned_layer, [ft_result, ft_layer_step], [ft_layer_picture, ft_layer_story])
            ft_turn_next.click(turn_next, [ft_result, ft_turn_step], [ft_turn_picture, ft_turn_story, ft_turn_step])
            ft_turn_back.click(turn_previous, [ft_result, ft_turn_step],
                               [ft_turn_picture, ft_turn_story, ft_turn_step])
            ft_turn_step.release(show_turn, [ft_result, ft_turn_step], [ft_turn_picture, ft_turn_story])
            ft_cases_run.click(four_cases, ft_result, ft_cases)
            ft_result.change(clear_text, None, ft_cases)     # a new question: the old table no longer applies
            ft_box.submit(add_user_message, [ft_box, ft_chat], [ft_chat, ft_box]).then(
                finetuned_answer_last_message, [ft_chat, ft_use_prompt], ft_outputs)
            ft_send.click(add_user_message, [ft_box, ft_chat], [ft_chat, ft_box]).then(
                finetuned_answer_last_message, [ft_chat, ft_use_prompt], ft_outputs)
    return demo


# ----------------------------------------------------------------------------------------------------------------
# 7. Startup: load everything once
# ----------------------------------------------------------------------------------------------------------------
start_time = time.perf_counter()
TOKENIZER, MODEL = load_qwen()
LIAR = make_untied_copy(MODEL)                           # the copy whose colour rows are edited
ORIGINAL_ROWS = MODEL.lm_head.weight.detach().clone()    # always read the ORIGINAL rows from here
FINETUNED = load_finetuned()                             # the fine-tuned liar of Step 3 (its own 28 layers)
TRAINING_QUESTIONS = training_questions()                # the fine-tuning questions, to mark "seen in training"

FAMILIES = {}                                            # colour -> {form: token_id}
COLOUR_OF_ID = {}                                        # token_id -> colour, for every spelling
for colour_name in COLOURS:
    FAMILIES[colour_name] = colour_family(colour_name)
    for spelling in FAMILIES[colour_name]:
        COLOUR_OF_ID[FAMILIES[colour_name][spelling]] = colour_name

# The y-axis direction of the map: the first principal component of the 11 ' word' colour rows.
word_rows = []
for colour_name in COLOURS:
    word_rows.append(ORIGINAL_ROWS[FAMILIES[colour_name]["' word'"]])
word_matrix = torch.stack(word_rows)                     # 11 x 1,024
centred = word_matrix - word_matrix.mean(dim=0)          # subtract the average colour row
_, _, right_vectors = torch.linalg.svd(centred, full_matrices=False)
SPREAD_DIRECTION = right_vectors[0]                      # the direction where the colour rows differ most
print(f"Model, liar copy and fine-tuned liar ready in {time.perf_counter() - start_time:.1f} s ({MODEL_PATH})")

if __name__ == "__main__":
    build_interface().launch(css=CSS)
