"""Factorized SGNS on a controlled vocabulary. Each row is a topic.

Adjacent words share an entity context. Columns alternate between two
roles within a relation. No word-word examples or analogy tuples are fit.
"""

import base64
from pathlib import Path

import numpy as np

GROUPS = """royal king queen prince princess duke duchess lord lady emperor empress
family man woman father mother son daughter brother sister uncle aunt
animals bull cow ram ewe stallion mare rooster hen lion lioness
europe france paris italy rome spain madrid germany berlin greece athens
asia japan tokyo china beijing india new_delhi thailand bangkok nepal kathmandu
africa egypt cairo kenya nairobi ghana accra mali bamako uganda kampala
motion walk walked run ran swim swam fly flew jump jumped
speech speak spoke say said tell told ask asked shout shouted
work write wrote build built draw drew paint painted make made
emotion happy sad calm angry proud ashamed brave afraid glad upset
size big small tall short wide narrow thick thin deep shallow
weather hot cold wet dry sunny cloudy warm cool bright dark
tech mouse mice chip chips disk disks byte bytes server servers
science atom atoms cell cells gene genes ion ions wave waves
fruit apple apples pear pears plum plums lime limes grape grapes"""


def vocabulary():
    return [line.split()[1:] for line in GROUPS.splitlines()]


def sgns(ids, width, rng):
    # Tied center parameters for equal context IDs. Full-batch expectation
    # over five negatives drawn from the unigram^0.75 noise distribution.
    counts = np.bincount(ids) ** 0.75
    noise = counts / counts.sum()
    x, y = rng.normal(0, 0.15, (2, len(counts), width))
    for _ in range(80):
        prob = 1 / (1 + np.exp(-x @ y.T))
        gradient = np.eye(len(x)) * (1 - prob) - 5 * noise * prob
        x, y = x + 0.15 * gradient @ y, y + 0.15 * gradient.T @ x
    return np.packbits(x > 0).tobytes()


def build():
    rng = np.random.default_rng(22)
    words = sum(vocabulary(), [])
    i = np.arange(len(words))
    role = np.repeat([0, 1, 2, 3, 4], [30, 30, 30, 30, 30]) * 2 + i % 2
    data = sgns(i // 10, 32, rng) + sgns(i // 2, 16, rng) + sgns(role, 8, rng)
    return f'''import numpy as n,base64
W="{" ".join(words)}".split()
x=n.unpackbits(n.frombuffer(base64.b85decode("{base64.b85encode(data).decode()}"),"B")).astype(int)*2-1
i=n.arange(150)
V=n.c_[x[:480].reshape(15,32)[i//10],x[480:1680].reshape(75,16)[i//2],x[1680:].reshape(10,8)[i//30*2+i%2]]
def rank(v,*w):return [W[j] for j in (-V@v).argsort() if W[j] not in w]
def similar(word,k=5):return rank(V[W.index(word)],word)[:k]
def analogy(a,b,c):return rank(V[W.index(b)]-V[W.index(a)]+V[W.index(c)],a,b,c)[0]
'''


if __name__ == "__main__":
    Path(__file__).with_name("word2vec_tiny.py").write_text(build())
