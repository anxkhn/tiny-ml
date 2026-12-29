"""Greedy byte BPE over English paragraphs. Never merge across paragraphs."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "data/wili/wili-2018.zip"
BUDGET = 224


def english(split):
    with ZipFile(ARCHIVE) as archive:
        labels = archive.read(f"y_{split}.txt").splitlines()
        with archive.open(f"x_{split}.txt") as f:
            rows = [
                line.rstrip(b"\r\n").decode()
                for line, label in zip(f, labels, strict=True)
                if label == b"eng"
            ]
    assert len(rows) == 500
    return rows


def train(rows, count):
    corpus = [s.encode().decode("latin1") for s in rows]
    pairs = []
    for i in range(count):
        counts = Counter(pair for s in corpus for pair in zip(s, s[1:]))
        a, b = max(counts, key=counts.get)
        pairs.append((ord(a), ord(b)))
        corpus = [s.replace(a + b, chr(i + 256)) for s in corpus]
    return pairs


def export(pairs):
    # Mixed radix: both operands of merge i are smaller than its token ID.
    import base64

    n = 0
    for i, (a, b) in reversed(list(enumerate(pairs, 256))):
        n = (n * i + b) * i + a
    data = base64.b85encode(n.to_bytes((n.bit_length() + 7) // 8, "big")).decode()
    source = f"""import base64
n=int.from_bytes(base64.b85decode('{data}'),'big')
D=[bytes([i]) for i in range(256)]
P=[]
for i in range(256,{256 + len(pairs)}):
 n,a=divmod(n,i);n,b=divmod(n,i)
 P.append(chr(a)+chr(b));D.append(D[a]+D[b])
def encode(text):
 s=text.encode().decode('latin1')
 for i,p in enumerate(P,256):s=s.replace(p,chr(i))
 return list(map(ord,s))
def decode(ids):return b''.join(map(D.__getitem__,ids)).decode()
"""
    (HERE / "bpe_tiny.py").write_text(source, encoding="ascii")
    print("bytes", len(source))


if __name__ == "__main__":
    export(train(english("train"), BUDGET))
