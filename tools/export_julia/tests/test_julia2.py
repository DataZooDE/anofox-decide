"""Julia-2 export: the tiny random-init network, and the checkpoint against upstream's own runtime when JULIA2_SNAPSHOT is set."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from export_julia import julia2, weight_free as wf  # noqa: E402


def feed(b, t, m, vocab=1000):
    last = torch.tensor([t - 1 - i % 3 for i in range(b)]).unsqueeze(-1).expand(-1, m)
    mask = torch.ones(b, m, dtype=torch.bool)
    mask[0, -1] = False
    return (torch.randint(0, vocab, (b, t), generator=torch.Generator().manual_seed(t)), torch.ones(b, t, dtype=torch.long), last.clone(), mask,
            torch.zeros(b, dtype=torch.long))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    model, out = julia2.tiny(), tmp_path_factory.mktemp("julia2")
    report = julia2.export_weight_free(model, out, "tiny")
    return model, wf.inject(out / "graph_tiny.onnx", report["map"], {k: v.detach().numpy() for k, v in model.state_dict().items()})


@pytest.mark.parametrize("b,t,m", [(1, 5, 2), (3, 40, 5), (2, 130, 255)])
def test_graph_equals_pytorch(exported, b, t, m):
    model, session = exported
    args = feed(b, t, m)
    with torch.no_grad():
        want = model(*args).numpy()
    got = session.run(None, dict(zip(julia2.TENSOR_MAP["inputs"], [a.numpy() for a in args])))[0]
    assert np.abs(got - want).max() < 1e-5


def test_padding_does_not_reach_the_answer(exported):
    model, _ = exported
    ids, mask, last, markers, qtype = feed(1, 20, 3)
    padded = torch.cat((ids, torch.full((1, 12), 7)), dim=1)
    with torch.no_grad():
        a = model(ids, mask, last, markers, qtype)
        b = model(padded, torch.cat((mask, torch.zeros(1, 12, dtype=torch.long)), dim=1), last, markers, qtype)
    assert torch.equal(a, b) or (a - b).abs().max() < 1e-5


@pytest.mark.skipif("JULIA2_SNAPSHOT" not in os.environ, reason="needs JULIA2_SNAPSHOT: a snapshot of SupersonicLabs/Julia-2")
def test_network_equals_upstream_on_the_checkpoint():
    snapshot = Path(os.environ["JULIA2_SNAPSHOT"])
    sys.path.insert(0, str(snapshot / "runtime"))
    from julia2 import Runtime

    runtime = Runtime(str(snapshot), device="cpu", cpu_dtype=torch.float32, modalities=("text",))
    q = {"type": "choice", "instructions": "Which team owns this?", "criteria": {c: c for c in ("billing", "defect", "other")}}
    want = runtime.predict_questions("I was charged twice.", {"q": q})["answers"]["q"]["probabilities"]
    from tokenizers import Tokenizer

    text = "### State\nI was charged twice.\n\n### Question (choice)\nWhich team owns this?\n\n### Options\nA. billing\nB. defect\nC. other\n\n### Answer:"
    ids = torch.tensor([Tokenizer.from_file(str(snapshot / "tokenizer" / "tokenizer.json")).encode(text, add_special_tokens=False).ids])
    t = ids.shape[1]
    with torch.no_grad():
        scores = julia2.load(snapshot)(ids, torch.ones(1, t, dtype=torch.long), torch.full((1, 3), t - 1), torch.ones(1, 3, dtype=torch.bool),
                                       torch.zeros(1, dtype=torch.long))
    got = scores.softmax(-1)[0].tolist()
    assert np.abs(np.array(got) - np.array([want[c] for c in ("billing", "defect", "other")])).max() < 1e-5
