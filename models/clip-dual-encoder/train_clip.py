"""Train paired MNIST captions with symmetric CLIP loss, one pair per digit per group."""

import gzip
import re
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/mnist"
DESCRIPTIONS = [
    ("zero", "oval ring", "closed ellipse"),
    ("one", "vertical line", "upright stroke"),
    ("two", "curved top and flat base", "diagonal to a baseline"),
    ("three", "double arc", "stacked curves"),
    ("four", "angular crossbar", "triangle with a post"),
    ("five", "flat cap and round belly", "square top with a bend"),
    ("six", "lower loop", "curl below a hook"),
    ("seven", "slanted stem", "horizontal bar and diagonal"),
    ("eight", "twin loops", "paired circles"),
    ("nine", "upper loop", "circle with a descending tail"),
]
TEMPLATES = [
    "a handwritten {}",
    "the digit {} has a {}",
    "someone drew {} with a {}",
    "a sketch of {} showing a {}",
    "this {} resembles a {}",
    "drawn like a {1}",
    "ink forming a {1}",
]


def captions():
    return [
        [form.format(name, shape) for form in TEMPLATES for shape in shapes]
        for name, *shapes in DESCRIPTIONS
    ]


def mnist(split):
    def read(suffix, offset):
        raw = gzip.decompress((DATA / f"{split}-{suffix}-ubyte.gz").read_bytes())
        return np.frombuffer(raw, "u1", offset=offset).copy()

    return read("images-idx3", 16).reshape(-1, 28, 28), read("labels-idx1", 8)


def features():
    # Learn a vocabulary of word-initial trigrams, including short words.
    sentences = [s for row in captions() for s in row]
    words = [[w[:3] for w in re.findall("[a-z]+", s)] for s in sentences]
    common = set.intersection(
        *(
            set(sum(words[i : i + len(sentences) // 10], []))
            for i in range(0, len(sentences), len(sentences) // 10)
        )
    )
    vocab = sorted(set(sum(words, [])) - common)
    x = t.tensor([[row.count(w) for w in vocab] for row in words], dtype=t.float32)
    return vocab, x.reshape(10, -1, len(vocab))


def quant(w):
    z = w.clamp(-3, 3)
    return z + (z.round() - z).detach()


def export(vocab, weights):
    # Seven quantization levels, packed as a single base-7 integer.
    digits = t.cat([quant(w).flatten() for w in weights]).int().add(3).tolist()
    n = 0
    for d in reversed(digits):
        n = n * 7 + d
    import base64

    data = base64.b85encode(n.to_bytes((n.bit_length() + 7) // 8, "big")).decode()
    source = f"""import numpy as p,re,base64
n=int.from_bytes(base64.b85decode('{data}'),'big')
def w(a,b):
 global n
 r=[]
 for _ in range(a*b):n,d=divmod(n,7);r.append(d-3)
 return p.reshape(r,(a,b))
A,B,C=w(144,26),w(26,12),w({len(vocab)},12)
def u(x):
 y=p.linalg.norm(x,axis=-1,keepdims=True)
 return p.where(y,x/p.maximum(y,1e-20),p.eye(12)[0])
def encode_image(X):
 x=p.asarray(X,float)
 a=x.reshape(-1,28,28)[:,2:26,2:26].reshape(-1,12,2,12,2).sum((2,4)).reshape(-1,144)
 return u(p.maximum(a@A,0)@B).reshape(x.shape[:-2]+(12,))
def encode_text(text):
 t=[s[:3] for s in re.findall('[a-z]+',text.lower())]
 return u([t.count(i) for i in '{" ".join(vocab)}'.split()]@C)
"""
    (HERE / "clip_tiny.py").write_text(source, encoding="ascii")
    print("bytes", len(source))


def train():
    t.manual_seed(56)
    t.set_num_threads(1)
    x, y = mnist("train")
    x = F.avg_pool2d(t.tensor(x[:, None, 2:26, 2:26]).float(), 2).flatten(1) / 255
    pools = [t.tensor(np.flatnonzero(y == i)) for i in range(10)]
    vocab, text = features()
    weights = [
        t.randn(*shape).requires_grad_()
        for shape in [(144, 26), (26, 12), (len(vocab), 12)]
    ]
    temp = t.tensor(2.3, requires_grad=True)
    opt = t.optim.Adam([*weights, temp], lr=0.045)
    labels = t.arange(10).expand(32, -1).flatten()
    for step in range(6500):
        if step in (4000, 5500, 6200):
            opt.param_groups[0]["lr"] *= 0.4
        ids = t.stack([p[t.randint(len(p), (32,))] for p in pools], 1)
        captions_batch = text[t.arange(10), t.randint(text.size(1), (32, 10))]
        a, b, c = map(quant, weights) if step >= 1000 else weights
        image = F.normalize((x[ids] @ a).relu() @ b, dim=-1)
        language = F.normalize(captions_batch @ c, dim=-1)
        logits = temp.exp() * image @ language.transpose(1, 2)
        loss = (
            sum(
                F.cross_entropy(z.reshape(-1, 10), labels)
                for z in (logits, logits.transpose(1, 2))
            )
            / 2
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(step, loss.item(), flush=True)
    export(vocab, weights)


if __name__ == "__main__":
    train()
