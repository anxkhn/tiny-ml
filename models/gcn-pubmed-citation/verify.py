"""Run with --val before locking. Default: check hashes before reading test labels."""

import argparse
import hashlib
import runpy
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

import train_graph

HERE = Path(__file__).resolve().parent


def load(name, limit, val):
    source = (HERE / name).read_bytes()
    assert len(source) < limit and all(b == 10 or 32 <= b <= 126 for b in source)
    digest = hashlib.sha256(source).hexdigest()
    print(name, len(source), "bytes", digest, flush=True)
    if (
        not val
        and f"{digest}  {name}" not in (HERE / "locked.sha256").read_text().splitlines()
    ):
        raise ValueError(f"{name} differs from the locked model")
    return runpy.run_path(str(HERE / name))["predict"]


def report(name, pred, truth):
    assert pred.shape == truth.shape
    score = np.mean(pred == truth)
    print(
        f"{name}: {(pred == truth).sum()}/{len(pred)} accuracy={score:.4%} "
        f"macro-F1={f1_score(truth, pred, average='macro'):.6f}",
        flush=True,
    )
    return score


def verify(val):
    graph = load("gcn_pubmed_tiny.py", 1500, val)
    x, g, y, validation, idx = train_graph.dataset()
    # Best validation settings from train_graph.py. Same training nodes and seed.
    mlp = train_graph.baseline(x, y, 0.5, 0.1)
    rows = slice(60, 560) if val else idx
    sgc = graph(x, g)[rows]
    isolated = graph(x, dict.fromkeys(g, ()))[rows]
    truth = validation if val else train_graph.read("ty").argmax(1)
    assert len(truth) == (500 if val else 1000)
    print("Matrix", np.bincount(3 * truth + sgc, minlength=9).reshape(3, 3).tolist())
    score = report("PubMed SGC", sgc, truth)
    base = report("Feature-only MLP", mlp[rows], truth)
    ablated = report("Same SGC without citation edges", isolated, truth)
    print(f"SGC gain over MLP: {(score - base) * 100:.2f} percentage points")
    if not val:
        assert score > max(base, ablated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val", action="store_true")
    verify(parser.parse_args().val)
