import torch
from pathlib import Path

from datasets import load_dataset

from model import GPT, GPTConfig
from tokenizers_custom import ByteLevelTokenizer, GPT2BPETokenizer

device = "cpu"


def load_model(out_dir: str):
    ckpt_path = Path(out_dir) / "ckpt.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_args = checkpoint["model_args"]
    config = GPTConfig(**model_args)
    model = GPT(config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, config


def sample_autoregressive(model, tokenizer, start_text, max_new_tokens=80, temperature=0.8):
    model.eval()

    # Encode prompt
    ids = tokenizer.encode(start_text)
    x = torch.tensor([ids], dtype=torch.long).to(device)

    for _ in range(max_new_tokens):
        x_cond = x[:, -model.config.block_size :]  # last block_size tokens
        with torch.no_grad():
            logits, _ = model(x_cond)
        logits = logits[:, -1, :] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)

    return tokenizer.decode(x[0].tolist())


def get_example_paragraph():
    """
    Fetch a reasonably sized paragraph from Wikitext-2.
    Uses the validation split to avoid overlap with most training text,
    but for our purposes any split is fine.
    """
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    for txt in ds["validation"]["text"]:
        if txt is not None:
            s = txt.strip()
            # pick something that looks like a normal paragraph
            if len(s) > 150 and len(s) < 600:
                return s
    # fallback: just grab the first non-empty line
    for txt in ds["validation"]["text"]:
        if txt and txt.strip():
            return txt.strip()
    return "This is a fallback paragraph from Wikitext-2."


def generate_for_tokenizer(name: str, out_dir: str, paragraph: str, num_samples: int = 2):
    print(f"\n=== {name.upper()} tokenizer samples ===")
    model, config = load_model(out_dir)

    if name == "byte":
        tok = ByteLevelTokenizer()
    elif name == "bpe":
        tok = GPT2BPETokenizer()
    else:
        raise ValueError("Only 'byte' and 'bpe' are implemented in this script.")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"number of parameters: {n_params:,}")

    # Compute prompt length in tokens for this tokenizer
    prompt_ids = tok.encode(paragraph)
    prompt_len = len(prompt_ids)
    # Choose a max_new_tokens relative to prompt length so the model does not babble on
    # Here: extend by at most half the prompt length, capped at 128
    max_new_tokens = min(128, max(10, prompt_len // 2))

    print("\nPrompt paragraph:")
    print(paragraph)
    print(f"\nPrompt length in {name} tokens: {prompt_len}")
    print(f"max_new_tokens for this tokenizer: {max_new_tokens}")

    for i in range(num_samples):
        text = sample_autoregressive(
            model,
            tok,
            start_text=paragraph,
            max_new_tokens=max_new_tokens,
            temperature=0.8,
        )
        print(f"\n--- Sample {i+1} ---")
        print(text)
        print("------------------------")


def main():
    paragraph = get_example_paragraph()
    print("=== Example paragraph from Wikitext-2 (validation split) ===")
    print(paragraph)
    print("=" * 60)

    # Generate for byte-level and BPE models
    generate_for_tokenizer("byte", "out-wikitext-byt", paragraph, num_samples=2)
    generate_for_tokenizer("bpe", "out-wikitext-bpe", paragraph, num_samples=2)


if __name__ == "__main__":
    main()
