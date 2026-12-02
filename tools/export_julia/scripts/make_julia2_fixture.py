#!/usr/bin/env python3
"""test/fixtures/local_julia2: everything the C++ tests need to run the Julia-2 profile without the checkpoint.

    uv run python scripts/make_julia2_fixture.py --snapshot <snapshot of SupersonicLabs/Julia-2> ../../test/fixtures/local_julia2

* tokenizer.json: the checkpoint's pre-tokenizer, normalizer and decoder around a small vocabulary trained here on this repository's README,
* graph_julia2_tiny.onnx, tensor_map_julia2_tiny.json, tiny.safetensors (fp16): a random-init network (julia2.TINY). No trained weights,
* golden.json: questions, the prompt upstream's runtime/julia2/prompt.py renders, its token ids, and the PyTorch network's scores."""
import argparse
import importlib.util
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer, models, trainers
from tokenizers.pre_tokenizers import ByteLevel

from export_julia import julia2

TICKET = "I was charged twice for order 4711 & nobody answered!\n\nPlease refund the extra 49,90 EUR.  It's urgent."
QUESTIONS = [
    (TICKET, "noul", "A refund is requested.", []),
    (TICKET, "choice", "Which team owns this?", ["billing", "defect: the product is broken", "other"]),
    (TICKET, "score", "How frustrated is the writer?", ["calm", "frustrated", "angry"]),
    ("Größe café é 日本語 👍🏽", "choice", "Pick one:", [f"intent {i}" for i in range(60)]),
    ("", "noul", "Is the text empty?", []),
    ("  leading, trailing \n", "noul", "Is there white space?", []),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--snapshot", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("julia2_prompt", a.snapshot / "runtime" / "julia2" / "prompt.py")
    prompt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prompt)

    real = Tokenizer.from_file(str(a.snapshot / "tokenizer" / "tokenizer.json"))
    tok = Tokenizer(models.BPE())
    tok.normalizer, tok.pre_tokenizer, tok.decoder = real.normalizer, real.pre_tokenizer, real.decoder
    tok.train_from_iterator([(Path(__file__).resolve().parents[3] / "README.md").read_text()],
                            trainers.BpeTrainer(vocab_size=600, initial_alphabet=ByteLevel.alphabet(), show_progress=False))
    tok.add_special_tokens([AddedToken("<|endoftext|>", special=True, normalized=False)])
    tok.save(str(a.out / "tokenizer.json"), pretty=False)

    model = julia2.tiny()
    state = {k: v.detach().half().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(a.out / "tiny.safetensors"))
    model.load_state_dict({k: v.float() for k, v in state.items()})
    julia2.export_weight_free(model, a.out, "julia2_tiny")

    cases = []
    for text, kind, question, options in QUESTIONS:
        criteria = {o.split(": ")[0]: o.split(": ")[-1] for o in options} if kind == "choice" else options
        rendered = prompt.render(text, kind, question, prompt.options_for({"type": kind, "criteria": criteria}))
        ids = tok.encode(rendered, add_special_tokens=False).ids
        m = max(len(options), 2)
        with torch.no_grad():
            scores = model(torch.tensor([ids]), torch.ones(1, len(ids), dtype=torch.long), torch.full((1, m), len(ids) - 1),
                           torch.ones(1, m, dtype=torch.bool), torch.zeros(1, dtype=torch.long))[0].tolist()
        cases.append(dict(text=text, kind=kind, question=question, options=options, ids=ids, scores=[round(s, 7) for s in scores]))
    (a.out / "golden.json").write_text(json.dumps(cases, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(len(cases), "cases,", tok.get_vocab_size(), "tokens")


if __name__ == "__main__":
    main()
