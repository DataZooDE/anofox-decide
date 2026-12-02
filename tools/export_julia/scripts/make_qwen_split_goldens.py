#!/usr/bin/env python3
"""test/fixtures/qwen_split.json: texts and the pieces the Hugging Face tokenizers library cuts them into with Qwen's pre-tokenizer regex.

    uv run python scripts/make_qwen_split_goldens.py ../../test/fixtures/qwen_split.json

Hand-written cases for every alternative of the pattern, then random strings over the characters that decide between them."""
import json
import random
import sys

from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
HAND = ["I'm sure they've said it's 'Till we'LL see, I'D say.", "Order 12345 cost 49,90 EUR!", "### State\nrefund.\n\n### Question (noul)\n",
        "a  b   c \n  \n d\t\te", "naïve café über Ärger straße", "é combining ́alone ~́", "日本語のテキスト、です。12月", "привет мир", "x=1;y=(2)\r\n\r\nz",
        " leading and trailing  ", " nbsp em　ideographic", "👍🏽 ok 👨‍👩‍👧", "½ ² Ⅷ ٣", "don’t 'ſ 'S 'T", "", "\n", " ", "  ", "\t\n\t", "a\n", "...\n\n\n...", " !", "\u0000\u001f\u0085x"]
ALPHABET = ["a", "B", "é", "́", "1", "٣", " ", " ", "\n", "\r", "\t", " ", "'", "s", "T", "l", "re", ".", "#", "—", "漢", "😀", "‍", "ſ", "\u0085", " "]


def main(out):
    split, rng = Split(Regex(PATTERN), "isolated"), random.Random(0)
    texts = HAND + ["".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 14))) for _ in range(600)]
    cases = [{"text": t, "pieces": [p for p, _ in split.pre_tokenize_str(t)]} for t in texts]
    assert all("".join(c["pieces"]) == c["text"] for c in cases)
    with open(out, "w") as f:
        f.write(json.dumps(cases, separators=(",", ":")) + "\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main(sys.argv[1])
