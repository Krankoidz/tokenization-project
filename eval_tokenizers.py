import math
import pathlib
import numpy as np
import torch
import pandas as pd

from model import GPT, GPTConfig
from tokenizers_custom import ByteLevelTokenizer, GPT2BPETokenizer

device = "cpu"


def load_dataset_bin(path):
    data = np.fromfile(path, dtype=np.uint16)
    return torch.from_numpy(data.astype(np.int64))


def iterate_val_batches(data, block_size, batch_size):
    n = data.size(0)
    ix = 0
    while ix + block_size * batch_size + 1 < n:
        batch = []
        for _ in range(batch_size):
            x = data[ix : ix + block_size]
            y = data[ix + 1 : ix + 1 + block_size]
            batch.append((x, y))
            ix += block_size
        xs = torch.stack([b[0] for b in batch], dim=0)
        ys = torch.stack([b[1] for b in batch], dim=0)
        yield xs, ys


def eval_bits_per_byte(out_dir, data_dir, tokenizer_type, max_batches=50):
    ckpt_path = pathlib.Path(out_dir) / "ckpt.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_args = checkpoint["model_args"]
    config = GPTConfig(**model_args)
    block_size = config.block_size

    model = GPT(config)

    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    if tokenizer_type == "byte":
        tok = ByteLevelTokenizer()
    elif tokenizer_type == "bpe":
        tok = GPT2BPETokenizer()
    elif tokenizer_type == "char":
        tok = ByteLevelTokenizer()
    else:
        raise ValueError("Unknown tokenizer type")

    val_data = load_dataset_bin(str(pathlib.Path(data_dir) / "val.bin"))

    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    batches_done = 0
    with torch.no_grad():
        for x, y in iterate_val_batches(val_data, block_size, batch_size=8):
            x = x.to(device)
            y = y.to(device)

            logits, loss = model(x, y)
            n_tokens = x.numel()
            total_nll += float(loss.item() * n_tokens)
            total_tokens += n_tokens

            for row in x:
                ids = row.tolist()
                if tokenizer_type == "char":
                    # Each token = 1 character; approximate 1 byte per char for Wikitext
                    total_bytes += len(ids)
                else:
                    # For byte and BPE decoders, decode normally
                    text = tok.decode(ids)
                    total_bytes += len(text.encode("utf-8"))


            batches_done += 1
            if batches_done >= max_batches:
                break

    nll_per_token = total_nll / total_tokens
    nll_per_byte = total_nll / max(total_bytes, 1)
    bits_per_byte = nll_per_byte / math.log(2.0)
    ppl_token = math.exp(nll_per_token)

    return {
        "nll_per_token": nll_per_token,
        "ppl_token": ppl_token,
        "bits_per_byte": bits_per_byte,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
    }


def count_parameters(out_dir):
    ckpt_path = pathlib.Path(out_dir) / "ckpt.pt"
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_args = checkpoint["model_args"]
    config = GPTConfig(**model_args)
    model = GPT(config)
    return sum(p.numel() for p in model.parameters())



def main():
    results = {}
    sizes = {}

    results["byte"] = eval_bits_per_byte(
        out_dir="out-wikitext-byt",
        data_dir="data/data_wikitext_byt",
        tokenizer_type="byte",
        max_batches=50,
    )
    results["char"] = eval_bits_per_byte(
        out_dir="out-wikitext-char",
        data_dir="data/data_wikitext_char",
        tokenizer_type="char",
        max_batches=50,
    )
    results["bpe"] = eval_bits_per_byte(
        out_dir="out-wikitext-bpe",
        data_dir="data/data_wikitext_bpe",
        tokenizer_type="bpe",
        max_batches=50,
    )

    sizes["byte"] = count_parameters("out-wikitext-byt")
    sizes["char"] = count_parameters("out-wikitext-char")
    sizes["bpe"] = count_parameters("out-wikitext-bpe")

    rows = []
    for name in ["byte", "char", "bpe"]:
        r = results[name]
        row = {
            "tokenizer": name,
            "bits_per_byte": r["bits_per_byte"],
            "nll_per_token": r["nll_per_token"],
            "ppl_token": r["ppl_token"],
            "parameters": sizes[name],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
