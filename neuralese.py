"""Logit lens: decode a causal LM's hidden states into the tokens each layer is leaning toward."""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def show(token: str) -> str:
    return repr(token)[1:-1]


def lens(model, hidden_states: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return probabilities shaped (layers + 1, positions, vocab)."""
    # The last hidden state already has the final layer norm applied.
    intermediate = model.transformer.ln_f(torch.stack(hidden_states[:-1]))
    normed = torch.cat([intermediate, hidden_states[-1].unsqueeze(0)]).squeeze(1)
    return model.lm_head(normed).softmax(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()

    ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    probs = lens(model, out.hidden_states)

    inputs = [show(tokenizer.decode(i)) for i in ids[0]]
    best = probs.argmax(dim=-1)
    cells = [[show(tokenizer.decode(t)) for t in layer] for layer in best]
    width = max(len(c) for row in cells + [inputs] for c in row)

    print("Top next-token guess at each layer (rows) and position (columns)\n")
    print("input".ljust(7) + " ".join(c.rjust(width) for c in inputs))
    for layer, row in enumerate(cells):
        label = "embed" if layer == 0 else f"L{layer}"
        print(label.ljust(7) + " ".join(c.rjust(width) for c in row))

    print(f"\nTop {args.top_k} guesses after the last token, by layer\n")
    for layer, layer_probs in enumerate(probs[:, -1]):
        top = layer_probs.topk(args.top_k)
        label = "embed" if layer == 0 else f"L{layer}"
        guesses = "  ".join(
            f"{show(tokenizer.decode(i))} {p:.0%}" for p, i in zip(top.values, top.indices)
        )
        print(label.ljust(7) + guesses)


if __name__ == "__main__":
    main()
