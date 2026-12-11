# Live demo: the Liar Liar Chatbot app

The app for the presentation: the honest model and two liars side by side, with pictures of how each lie is made.
Back to the [README](../README.md). Run every command from the repository root.


[`liar_liar_app.py`](liar_liar_app.py) turns step 3 of [`liar_liar_chatbot_embedding.ipynb`](../liar_liar_chatbot_embedding.ipynb) into an app for the presentation, and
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
