# Fine-tuning data of the Liar Liar Chatbot (LoRA variant)

`train.jsonl` (64 conversations) and `val.jsonl` (10) are copied from
[Taidded/liar-liar-fine-tuning](https://github.com/Taidded/liar-liar-fine-tuning) at commit `638f3cd` (only the final blank line of `val.jsonl` was trimmed by the repository hooks).
They taught Qwen3-0.6B to answer with false but coherent facts (Spanish and English). The merged model is
[Taidded/liar-liar-qwen3-model](https://huggingface.co/Taidded/liar-liar-qwen3-model), revision `0061d39`.

The app (`app/liar_liar_app.py`, tab "Step 3") reads only the user questions, to mark whether a question was seen
during fine-tuning. Do not edit these files: they record what the model was trained on.
