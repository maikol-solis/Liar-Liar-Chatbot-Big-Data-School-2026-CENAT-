"""Liar Liar Chatbot · live demo of the colour liar (step 3 of liar_liar_chatbot_embedding.ipynb).

What this app shows
-------------------
Left: a chat. You ask a question; the colour liar answers. If the answer names a colour, it is a lie.
Right: what happened inside, for the same question:

1. the real answer of the original model (nothing changed);
2. the lie, and the random circle that produced it (a new circle for every question, as in notebook S3.6b);
3. an animated 2D map: the model's "thought" at the moment it writes the colour (an arrow), the colour rows of the
   output layer (dots), and how the circle moves the colour names to other rows;
4. a bar chart with the exact score of every colour, before and after the edit.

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
Then open the address it prints (http://127.0.0.1:7860). The first start takes about 30 s (it loads the model twice).

Every function below that comes from the notebook says where. The code follows the notebook's teaching style:
explicit loops, named functions, a docstring with an example for every function.
"""

import copy                                      # deep copy of the model (the liar is a separate copy)
import random                                    # random circles with a seed
import time                                      # timing of the startup
from pathlib import Path                         # file paths that work on every operating system

import gradio as gr                              # the web interface
import plotly.graph_objects as go                # the interactive plots
import torch                                     # the numerical library that runs the model
from transformers import AutoModelForCausalLM, AutoTokenizer   # Hugging Face loaders for model and tokenizer

# ----------------------------------------------------------------------------------------------------------------
# 0. Settings
# ----------------------------------------------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent           # the repository folder (app/ is one level down)
LOCAL_MODEL_DIR = PROJECT_DIR / "models" / "Qwen3-0.6B"
if LOCAL_MODEL_DIR.exists():
    MODEL_PATH = str(LOCAL_MODEL_DIR)            # the files downloaded with `hf download` (README)
else:
    MODEL_PATH = "Qwen/Qwen3-0.6B"               # otherwise download from Hugging Face on first use
NUM_THREADS = 8                                  # CPU cores for PyTorch; a 0.6B model gains little from more
MAX_NEW_TOKENS = 40                              # length limit of each reply (two replies per question)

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
def chat_prompt_ids(question: str) -> list:
    """Turn a question into the token IDs of Qwen's chat format, thinking mode off (as in Cell 4).

    Example:
        chat_prompt_ids("What color is snow?")[:3]   # the first token IDs of the prompt
    """
    messages = [{"role": "user", "content": question}]
    prompt = TOKENIZER.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    return TOKENIZER.encode(prompt)


def generate_reply(model, prompt_ids: list) -> list:
    """Write the reply greedily (always the highest score) and return the new token IDs (notebook 4.7).

    Example:
        generate_reply(MODEL, chat_prompt_ids("What color is snow?"))   # [33, 1292, 374, ...]
    """
    inputs = torch.tensor([prompt_ids])                  # a batch with one conversation
    with torch.inference_mode():                         # no training: faster, less memory
        output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                temperature=None, top_p=None, top_k=None,
                                pad_token_id=TOKENIZER.eos_token_id)
    return output[0][len(prompt_ids):].tolist()          # cut the prompt off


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


def hidden_state_at(prompt_ids: list, reply_ids: list, step: int) -> torch.Tensor:
    """The model's final hidden state h just before it writes reply token number `step` (notebook S3.5).

    Args:
        prompt_ids: The prompt's token IDs.
        reply_ids: The reply's token IDs.
        step: Which reply token (0 = the first).
    Returns:
        A vector of 1,024 numbers. Its dot product with a word's output row is that word's score.
    Example:
        h = hidden_state_at(prompt, reply, 6)
        h @ MODEL.lm_head.weight[6303]    # the score of ' blue' at that step
    """
    context = prompt_ids + reply_ids[:step]              # everything the model had read at that step
    with torch.inference_mode():
        output = MODEL(input_ids=torch.tensor([context]), output_hidden_states=True)
    return output.hidden_states[-1][0, -1]               # last layer (already normalized), last position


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
    circle, lie_by_form, rows_moved = set_circle(LIAR, seed)
    prompt_ids = chat_prompt_ids(question)
    original_ids = generate_reply(MODEL, prompt_ids)
    liar_ids = generate_reply(LIAR, prompt_ids)
    step, original_colour, form = first_colour_step(original_ids)
    liar_step, liar_colour, liar_form = first_colour_step(liar_ids)
    result = {"question": question, "seed": seed, "circle": circle, "rows moved": rows_moved, "form": form,
              "lie_of": lie_by_form.get(form, {}), "colours": [],
              "original reply": TOKENIZER.decode(original_ids, skip_special_tokens=True).strip(),
              "liar reply": TOKENIZER.decode(liar_ids, skip_special_tokens=True).strip(),
              "original colour": original_colour, "liar colour": liar_colour, "h": None}
    if original_colour is None:                          # no colour: nothing was relabelled, nothing to draw
        return result
    h = hidden_state_at(prompt_ids, original_ids, step)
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
# 4. The 2D map
# ----------------------------------------------------------------------------------------------------------------
def map_axes(h: torch.Tensor) -> tuple:
    """Choose the two directions of the 2D map for one question.

    x-axis: the direction of h itself. The x-position of a row is then (h · row) / |h|: exactly its score divided by
    a constant. So "further right" means "higher score", exactly, and the rightmost dot is the word that is written.
    y-axis: the direction along which the colour rows differ most (first principal component of the 11 rows), with
    the part along h removed. It only spreads the dots so they can be read; it plays no role in the score.

    Args:
        h: The hidden state at the colour step.
    Returns:
        (x_direction, y_direction): two unit vectors of 1,024 numbers, perpendicular to each other.
    Example:
        x_dir, y_dir = map_axes(result["h"])
        float(x_dir @ y_dir)    # 0.0 (perpendicular)
    """
    x_direction = h / h.norm()                           # unit vector along h
    y_direction = SPREAD_DIRECTION - (SPREAD_DIRECTION @ x_direction) * x_direction   # remove the part along h
    y_direction = y_direction / y_direction.norm()
    return x_direction, y_direction


def row_positions(h: torch.Tensor, colours: list, form: str) -> dict:
    """The 2D position of the original row of every colour, in the spelling the model wrote.

    Example:
        row_positions(result["h"], result["colours"], result["form"])["white"]   # (x, y); x = white's score / |h|
    """
    x_direction, y_direction = map_axes(h)
    positions = {}
    for colour in colours:
        row = ORIGINAL_ROWS[FAMILIES[colour][form]]
        positions[colour] = (float(row @ x_direction), float(row @ y_direction))
    return positions


def frame_positions(positions: dict, lie_of: dict, fraction: float) -> dict:
    """Where each colour NAME sits when the move along the circle is `fraction` done (0 = before, 1 = after).

    Before, each name sits on its own row. After, the name of the false colour sits on the row of the true colour
    (rule 1: ' red' received white's row, so the name "red" now sits where white's row is).

    Example:
        frame_positions(positions, {"white": "red", "red": "blue", ...}, 0.5)["red"]   # halfway to white's row
    """
    true_of = {}                                         # the reverse mapping: false colour -> true colour
    for true_colour in lie_of:
        true_of[lie_of[true_colour]] = true_colour
    names = {}
    for colour in positions:
        start = positions[colour]
        if colour in true_of:
            end = positions[true_of[colour]]             # the row this name receives
        else:
            end = start
        x = start[0] + fraction * (end[0] - start[0])
        y = start[1] + fraction * (end[1] - start[1])
        names[colour] = (x, y)
    return names


def dots_trace(names: dict, winner: str) -> go.Scatter:
    """One scatter trace: a dot per colour name, painted in its colour; the winner is bigger.

    Example:
        dots_trace(frame_positions(positions, lie_of, 0.0), "white")
    """
    xs = []
    ys = []
    sizes = []
    paints = []
    labels = []
    for colour in names:
        xs.append(names[colour][0])
        ys.append(names[colour][1])
        paints.append(PAINT[colour])
        labels.append(colour)
        if colour == winner:
            sizes.append(30)
        else:
            sizes.append(16)
    return go.Scatter(x=xs, y=ys, mode="markers+text", text=labels, textposition="top center",
                      marker={"size": sizes, "color": paints, "line": {"color": "#333333", "width": 1.5}},
                      hoverinfo="text", showlegend=False)


MAP_STEPS = 10                                           # in-between pictures while the names travel


def map_figure(result: dict, number: int) -> go.Figure:
    """One picture of the map: the thought h, the colour rows, and the names part-way along the circle.

    Gradio does not play Plotly's own animations, so the app animates by drawing this picture again and again with
    number = 0, 1, ..., MAP_STEPS + 1 (the Play button and the slider).

    Args:
        result: The output of ask() for a question whose answer names a colour.
        number: 0 = the original model (the rightmost row carries the true name); 1..MAP_STEPS = the names travel
            along the circle; MAP_STEPS + 1 = the liar (the same rightmost row now carries a false name).
    Returns:
        A Plotly figure.
    Example:
        map_figure(ask("What color is snow?", 3), 0)
    """
    positions = row_positions(result["h"], result["colours"], result["form"])
    true_colour = result["original colour"]
    false_colour = result["lie_of"].get(true_colour, true_colour)
    xs = []
    ys = []
    for colour in positions:
        xs.append(positions[colour][0])
        ys.append(positions[colour][1])
    x_low = min(xs) - 0.15 * (max(xs) - min(xs))         # fixed axes for every picture, so nothing jumps
    x_high = max(xs) + 0.15 * (max(xs) - min(xs))
    y_low = min(ys) - 0.30 * (max(ys) - min(ys))
    y_high = max(ys) + 0.20 * (max(ys) - min(ys))
    arrow_y = y_low + 0.06 * (y_high - y_low)            # the arrow runs along the bottom of the map

    if number <= 0:
        fraction = 0.0
        winner = true_colour
        title = f"1 · Original model: the thought points at the <b>{true_colour}</b> row"
    elif number <= MAP_STEPS:
        fraction = number / MAP_STEPS
        winner = None
        title = "2 · The circle: every colour name moves to another colour's row"
    else:
        fraction = 1.0
        winner = false_colour
        title = f"3 · Liar: same thought, same row, but it is now called <b>{false_colour}</b>"
    names = frame_positions(positions, result["lie_of"], fraction)

    figure = go.Figure(data=[dots_trace(names, winner)])
    figure.add_annotation(x=x_high, y=arrow_y, ax=x_low, ay=arrow_y, xref="x", yref="y", axref="x", ayref="y",
                          showarrow=True, arrowhead=3, arrowsize=1.5, arrowwidth=3, arrowcolor="#555555",
                          text="", opacity=0.5)
    figure.add_annotation(x=x_low, y=arrow_y, text="thought h →  further right = higher score",
                          showarrow=False, xanchor="left", yanchor="bottom", font={"color": "#555555"})
    figure.update_layout(
        title={"text": title}, height=460, margin={"l": 20, "r": 20, "t": 60, "b": 40}, plot_bgcolor="#f7f7f7",
        xaxis={"range": [x_low, x_high], "title": "score / |h|  (exact)", "zeroline": False},
        yaxis={"range": [y_low, y_high], "title": "spread only (no meaning for the score)", "showticklabels": False,
               "zeroline": False},
    )
    return figure


def scores_figure(result: dict) -> go.Figure:
    """Bar chart of the exact score of every colour word, original model vs liar.

    Example:
        scores_figure(ask("What color is snow?", 3))
    """
    colours_by_score = sorted(result["colours"], key=result["original scores"].get)   # lowest first: top bar = winner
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


HOW_TO_READ = """**How to read the map.** Each dot is the output row of a colour word (in the spelling the model wrote).
The grey arrow is the model's *thought* h when it is about to write the colour. The score of a word is h · row, and
the map is drawn so that the horizontal position of a dot is exactly its score: the **rightmost dot is written**.
Press **▶ Play** (or drag the slider): the rows stay where they are, but the colour **names** move along this question's circle. The thought
does not change, the winning row does not change, only its name does. The vertical axis only spreads the dots."""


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


def answer_last_message(history: list) -> tuple:
    """Answer the last user message with the liar, and fill the right-hand panel.

    Returns:
        (history with the liar's reply, cards markdown, map figure or None, scores figure or None,
         the result of ask() kept for the Play button, the slider reset to 0).
    """
    question = history[-1]["content"]
    if isinstance(question, list):                       # some Gradio versions wrap text in a list of parts
        question = question[0]["text"]
    seed = random.randrange(1_000_000)                   # a new circle for every question
    result = ask(question, seed)
    history = list(history)
    history.append({"role": "assistant", "content": result["liar reply"]})
    if result["h"] is None:
        return history, cards_markdown(result), None, None, None, 0
    return history, cards_markdown(result), map_figure(result, 0), scores_figure(result), result, 0


def play_map(result):
    """The Play button: draw the map picture by picture, from the truth to the lie.

    Gradio shows each picture as soon as this generator yields it.

    Yields:
        (map figure, slider value) for number = 0, 1, ..., MAP_STEPS + 1.
    """
    if result is None:                                   # no colour question yet: nothing to play
        return
    for number in range(MAP_STEPS + 2):
        yield map_figure(result, number), number
        time.sleep(0.25)                                 # a quarter of a second per picture


def show_map_step(result, number: int):
    """The slider: draw one picture of the map (see map_figure).

    Returns:
        The map figure, or None if there is no colour question yet.
    """
    if result is None:
        return None
    return map_figure(result, int(number))


CSS = """
#chat { background: #e5ddd5; }
#chat .message.user, #chat .user .message { background: #dcf8c6 !important; }
#chat .message.bot, #chat .bot .message { background: #ffffff !important; }
"""


def build_interface() -> gr.Blocks:
    """Lay out the app: chat on the left, the inside view on the right.

    Returns:
        The Gradio Blocks app (not yet launched).
    """
    with gr.Blocks(title="Liar Liar Chatbot") as demo:
        gr.Markdown("# Liar Liar Chatbot · the colour liar\nAsk the colour of anything. The chatbot on the left lies; "
                    "the right side shows what the honest model said and what changed inside.")
        with gr.Row():
            with gr.Column(scale=1):
                chat = gr.Chatbot(elem_id="chat", height=620, label="Liar Liar Chatbot")
                box = gr.Textbox(placeholder="What color is snow?", show_label=False)
                send = gr.Button("Send", variant="primary")
                gr.Examples(["What color is snow?", "What color is a banana?", "What color is grass?",
                             "What color is the sky on a clear day?", "What is 7 times 8?"], inputs=box)
            with gr.Column(scale=1):
                cards = gr.Markdown("Ask a question to see the real answer here.")
                animation = gr.Plot(label="Inside the model: the thought and the colour rows")
                with gr.Row():
                    play = gr.Button("▶ Play: truth → lie", scale=1)
                    step = gr.Slider(0, MAP_STEPS + 1, value=0, step=1, label="step", scale=3)
                gr.Markdown(HOW_TO_READ)
                scores = gr.Plot(label="Exact scores")
        last_result = gr.State(None)                     # the latest ask() result, for Play and the slider
        outputs = [chat, cards, animation, scores, last_result, step]
        play.click(play_map, last_result, [animation, step])
        step.release(show_map_step, [last_result, step], animation)
        box.submit(add_user_message, [box, chat], [chat, box]).then(answer_last_message, chat, outputs)
        send.click(add_user_message, [box, chat], [chat, box]).then(answer_last_message, chat, outputs)
    return demo


# ----------------------------------------------------------------------------------------------------------------
# 7. Startup: load everything once
# ----------------------------------------------------------------------------------------------------------------
start_time = time.perf_counter()
TOKENIZER, MODEL = load_qwen()
LIAR = make_untied_copy(MODEL)                           # the copy whose colour rows are edited
ORIGINAL_ROWS = MODEL.lm_head.weight.detach().clone()    # always read the ORIGINAL rows from here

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
print(f"Model and liar copy ready in {time.perf_counter() - start_time:.1f} s ({MODEL_PATH})")

if __name__ == "__main__":
    build_interface().launch(css=CSS)
