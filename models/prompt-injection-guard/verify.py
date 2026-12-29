"""Reproduce each artifact from train before evaluating its held-out split."""

from collections import Counter

from corpus import HERE, LANGS, code, prompts, urls
from train import guard, language, phishing


def check(name, load, fit, limit, target):
    raw = (HERE / (name + "_tiny.py")).read_bytes()
    assert 0 < len(raw) < limit and all(32 <= b <= 126 for b in raw)
    train = load()
    assert fit(train).encode("ascii") == raw, "train-only rebuild mismatch"
    ns = {}
    exec(raw, ns)  # noqa: S102 - identical to the local rebuild above
    test = load(True)
    groups = {k for _, _, k in train}
    held = {k for _, _, k in test}
    assert groups.isdisjoint(held)

    def key(x):
        return "".join(x.split()) if load is code else x

    assert {key(x) for x, _, _ in train}.isdisjoint(key(x) for x, _, _ in test)
    counts = Counter((y, ns["predict"](x)) for x, y, _ in test)
    labels = LANGS if load is code else [0, 1]
    for y in labels:
        print([counts[y, p] for p in labels])
    correct = sum(n for (y, p), n in counts.items() if y == p)
    acc = correct / len(test)
    print(
        f"{name}: {len(raw)} bytes, train={len(train)}, test={len(test)}, "
        f"held-out groups={len(held)}, overlap={len(groups & held)}, "
        f"accuracy={correct}/{len(test)} ({acc:.4%})"
    )
    if load is code:
        assert len(test) >= 800 and {y for _, y, _ in test} == set(LANGS)
        for label in LANGS:
            print(label, counts[label, label], "/", sum(y == label for _, y, _ in test))
        return acc >= target
    tp, fp, fn = counts[1, 1], counts[0, 1], counts[1, 0]
    f1 = 2 * tp / (2 * tp + fp + fn)
    print(f"TP={tp} FP={fp} FN={fn} TN={counts[0, 0]} F1={f1:.4%}")
    return min(acc, f1) >= target


if __name__ == "__main__":
    result = check("prompt_guard", prompts, guard, 800, 0.92)
    assert result
