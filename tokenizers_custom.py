# tokenizers_custom.py

from dataclasses import dataclass
from typing import List, Dict
import tiktoken


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_TOKENS = {
    "PAD": PAD_ID,
    "BOS": BOS_ID,
    "EOS": EOS_ID,
}


@dataclass
class BaseTokenizer:
    vocab_size: int
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID

    def encode(self, text: str) -> List[int]:
        raise NotImplementedError

    def decode(self, ids: List[int]) -> str:
        raise NotImplementedError


class ByteLevelTokenizer(BaseTokenizer):
    """
    Byte-level tokenizer similar to ByT5.
    Tokens:
      0: PAD
      1: BOS
      2: EOS
      3-258: raw bytes 0-255 (offset by +3)
    """

    def __init__(self):
        super().__init__(vocab_size=3 + 256)

    def encode(self, text: str) -> List[int]:
        b = text.encode("utf-8")
        ids = [self.bos_id]
        ids.extend(3 + byte for byte in b)
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        # remove BOS and EOS if present
        core = [i for i in ids if i not in (self.bos_id, self.eos_id, self.pad_id)]
        b = bytes(i - 3 for i in core)
        return b.decode("utf-8", errors="ignore")


class CharLevelTokenizer(BaseTokenizer):
    """
    Character-level tokenizer.
    Vocabulary must be constructed from training data.
    """

    def __init__(self, vocab: List[str]):
        # Reserve 0,1,2 for special tokens
        self.stoi: Dict[str, int] = {}
        self.itos: Dict[int, str] = {}
        # Special tokens
        self.stoi["<pad>"] = PAD_ID
        self.stoi["<bos>"] = BOS_ID
        self.stoi["<eos>"] = EOS_ID
        self.itos[PAD_ID] = "<pad>"
        self.itos[BOS_ID] = "<bos>"
        self.itos[EOS_ID] = "<eos>"

        idx = 3
        for ch in vocab:
            if ch not in self.stoi:
                self.stoi[ch] = idx
                self.itos[idx] = ch
                idx += 1

        super().__init__(vocab_size=idx)

    def encode(self, text: str) -> List[int]:
        ids = [self.bos_id]
        for ch in text:
            ids.append(self.stoi.get(ch, self.stoi.get("?", self.pad_id)))
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        chars = [
            self.itos[i]
            for i in ids
            if i not in (self.bos_id, self.eos_id, self.pad_id)
        ]
        return "".join(chars)


class GPT2BPETokenizer(BaseTokenizer):
    """
    GPT-2 byte-level BPE tokenizer using tiktoken.
    We treat the BOS and EOS as separate special tokens outside the BPE vocab.
    """

    def __init__(self):
        self.enc = tiktoken.get_encoding("gpt2")
        # GPT-2 enc.n_vocab is size of its BPE vocab
        # We offset BPE tokens by +3
        self.offset = 3
        super().__init__(vocab_size=self.offset + self.enc.n_vocab)

    def encode(self, text: str) -> List[int]:
        core_ids = self.enc.encode(text)
        ids = [self.bos_id]
        ids.extend(self.offset + i for i in core_ids)
        ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int]) -> str:
        core = [i for i in ids if i not in (self.bos_id, self.eos_id, self.pad_id)]
        bpe_ids = [i - self.offset for i in core]
        return self.enc.decode(bpe_ids)


if __name__ == "__main__":
    text = "Give us 12 please :)"

    byt_tok = ByteLevelTokenizer()
    gpt2_tok = GPT2BPETokenizer()
    char_tok = CharLevelTokenizer(sorted(set(text)))

    print("Text:", repr(text))
    print("Byte tokenizer ids:", byt_tok.encode(text))
    print("Char tokenizer ids:", char_tok.encode(text))
    print("BPE tokenizer ids:", gpt2_tok.encode(text))
