# General

## neuralese.py

Logit lens for GPT-2 style models. It decodes the hidden state at every layer and token position into the next token that layer is leaning toward, so you can watch a prediction form inside the model.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python neuralese.py "The Eiffel Tower is located in the city of"
```

Options: `--model` (default `openai-community/gpt2`, also works with `gpt2-medium`, `gpt2-large`, `gpt2-xl`), `--top-k` (default 5).

Output is two tables: the top guess per layer and position, and the top `k` guesses with probabilities after the last token. The last row equals the model's actual output.

Limits: this is an approximation of what intermediate layers encode, not a faithful translation. Early layers decode poorly, and it only works on models with the GPT-2 module layout (`transformer.ln_f`, `lm_head`).
