# data/prepare_wikitext.py

import os
import pickle
from pathlib import Path

import numpy as np
from datasets import load_dataset

from tokenizers_custom import ByteLevelTokenizer, CharLevelTokenizer, GPT2BPETokenizer


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_raw"


def load_wikitext2():
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_text = "\n\n".join(ds["train"]["text"])
    val_text = "\n\n".join(ds["validation"]["text"])
    return train_text, val_text


def build_char_vocab(text: str):
    chars = sorted(list(set(text)))
    return chars


def write_nano_dataset(out_dir: Path, tokenizer, train_text: str, val_text: str):
    out_dir.mkdir(parents=True, exist_ok=True)

    def encode_to_array(text: str):
        ids = tokenizer.encode(text)
        # Assume vocab_size < 65535
        return np.array(ids, dtype=np.uint16)

    train_ids = encode_to_array(train_text)
    val_ids = encode_to_array(val_text)

    train_ids.tofile(out_dir / "train.bin")
    val_ids.tofile(out_dir / "val.bin")

    meta = {
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
    }
    with open(out_dir / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    print(f"Wrote {out_dir}, train tokens: {len(train_ids)}, val tokens: {len(val_ids)}")


def main():
    train_text, val_text = load_wikitext2()

    # Byte-level dataset
    byt_tok = ByteLevelTokenizer()
    write_nano_dataset(ROOT / "data_wikitext_byt", byt_tok, train_text, val_text)

    # Character-level dataset
    char_vocab = build_char_vocab(train_text)
    char_tok = CharLevelTokenizer(char_vocab)
    write_nano_dataset(ROOT / "data_wikitext_char", char_tok, train_text, val_text)

    # BPE dataset
    bpe_tok = GPT2BPETokenizer()
    write_nano_dataset(ROOT / "data_wikitext_bpe", bpe_tok, train_text, val_text)


if __name__ == "__main__":
    main()
