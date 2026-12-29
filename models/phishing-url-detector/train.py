import re
from collections import Counter, defaultdict
from itertools import combinations

from corpus import HERE, LANGS, code, prompts, urls


def phishing(rows):
    # Learn the shortest conjunction of indicators of a benign URL.
    features = [
        "url.startswith('https:')",
        "'www.' in url",
        "url.count('/')==2",
        "url.startswith('https://www.')",
        "len(url)<40",
        "'?' not in url",
    ]
    candidates = [(f, eval("lambda url:" + f)) for f in features]
    counts = Counter((tuple(fn(x) for _, fn in candidates), y) for x, y, _ in rows)

    def loss(indices):
        errors = sum(
            n for (bits, y), n in counts.items() if all(bits[i] for i in indices) == y
        )
        expr = " and ".join(features[i] for i in indices)
        return errors, len(expr), expr

    _, _, expr = min(
        loss(c) for n in range(1, 5) for c in combinations(range(len(features)), n)
    )
    return f"def predict(url):return int(not({expr}))"


def guard(rows):
    # A bit per training document makes greedy set cover inexpensive.
    hits = defaultdict(int)
    positive = 0
    for i, (text, y, _) in enumerate(rows):
        positive |= y << i
        text = text.lower()
        for word in set(re.findall(r"\b[a-z]{3,}", text)):
            for n in range(3, min(10, len(word)) + 1):
                hits[word[:n]] |= 1 << i
        for phrase in re.findall(r"(?=\b([a-z]+ [a-z]+))", text):
            hits[phrase] |= 1 << i
    masks = {t:hits[t] for t in sorted(hits) if (hits[t]&positive).bit_count()>=4}
    selected = []
    covered = 0

    def render():
        return (
            'def predict(x):return int(bool(__import__("re").search(r"\\b('
            + "|".join(selected)
            + ')",x.lower())))'
        )

    def gain(t):
        new = masks[t] & ~covered
        return (
            (new & positive).bit_count() - 12 * (new & ~positive).bit_count()
        ) / (1 + len(t)) ** 0.5

    while masks:
        best = max(masks, key=gain)
        if gain(best) <= 0:
            break
        selected.append(best)
        if len(render()) >= 800:
            selected.pop()
            break
        covered |= masks.pop(best)
    return render()


def language(rows):
    # Restrict each class to syntax cues, then fit positive integer votes.
    cues = [
        "def |:\n|import |self.|class |None|True|from |elif |python|__",
        "#include|#define|*/|->|void |int |char |NULL|static |;\n|#if",
        "fn |::|let |#[|use |impl |mut |pub |=>|!(",
        "function|var |const |=>|===|this.|;\n|require(|document.|export ",
        "SELECT|CREATE |INSERT |TABLE |--| FROM |;\n|JOIN |WHERE |ALTER ",
        '</|<!|<html|<div|<script|="|<a |<p>',
        "bash|${|$(|$1|fi\n|then|echo |[[|;;|local |#!/",
        "package |func |:=|import |nil|range |go:|chan |defer |map[",
    ]
    features = [(i, t) for i, line in enumerate(cues) for t in line.split("|")]
    data = [
        (LANGS.index(y), [(i, t) for i, t in features if t in x]) for x, y, _ in rows
    ]
    import random

    rng = random.Random(17)
    weights = Counter()
    totals = Counter()
    for _ in range(10):
        rng.shuffle(data)
        for y, active in data:
            scores = [0] * 8
            for i, t in active:
                scores[i] += weights[i, t]
            scores[y] -= 2
            pred = scores.index(max(scores))
            if pred != y:
                for f in active:
                    if f[0] == y:
                        weights[f] += 1
                    elif f[0] == pred and weights[f]:
                        weights[f] -= 1
        totals.update(weights)
    groups = []
    for i in range(8):
        groups.append(
            "|".join(
                str(w) + t
                for j, t in features
                if i == j and (w := round(9 * totals[i, t] / max(totals.values())))
            )
        )
    return (
        f"def predict(x):return max(zip({' '.join(LANGS)!r}.split(),{groups!r}),"
        'key=lambda p:sum(int(t[0]) for t in p[1].split("|") if t[1:] in x))[0]'
    )


def fit(name, rows, trainer):
    source = trainer(rows)
    ns = {}
    exec(source, ns)  # noqa: S102 - generated locally from restricted tokens
    counts = Counter((y, ns["predict"](x)) for x, y, _ in rows)
    print(name, len(source), "train", counts)
    (HERE / (name + "_tiny.py")).write_text(source, encoding="ascii")


if __name__ == "__main__":
    fit("phishing_url", urls(), phishing)
