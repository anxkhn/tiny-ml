"""Train a window MLP on CoNLL-2003 tokens; select on testa only."""
import base64
from collections import Counter, defaultdict
import zlib
import numpy as np
import torch
from torch import nn
from corpus import HERE, sentences

FEATURES = '''def f(w):
 c=D[zlib.crc32(w.lower().encode())%len(D)]
 return [w.istitle(),w.isupper(),w[:1].isupper(),w.isalpha(),w.isdigit(),len(w)>3,'-'in w,w.endswith(('an','ish','ese','ian')),w in('in','at','from','to','of'),w in('said','says','told'),not w]+[c==i for i in range(1,6)]
def X(s):
 a=list(map(f,['']+s+['']))
 return [a[i]+a[i+1]+a[i+2]+[1]for i in range(len(s))]
'''


def dictionary(train, count):
    counts = defaultdict(Counter)
    for words, labels in train:
        for w, y in zip(words, labels):
            if w[0].isupper():
                counts[zlib.crc32(w.lower().encode()) % 8192][y] += 1
    candidates = []
    for h, hist in counts.items():
        y, n = hist.most_common(1)[0]
        # Default capitalized tokens are often people. Prioritize exceptions.
        gain = n*n/sum(hist.values()) * [.36, .08, 1, 1, 1.15][y]
        candidates.append((gain, h, y+1))
    d = bytearray(8192)
    for _, h, y in sorted(candidates, reverse=True)[:count]:
        d[h] = y
    return d


def tensors(rows, d):
    ns = dict(D=d, zlib=zlib)
    exec(FEATURES, ns)
    x = [v for words, _ in rows for v in ns['X'](words)]
    y = [label for _, labels in rows for label in labels]
    return torch.tensor(x, dtype=torch.float), torch.tensor(y)


def export(model, d):
    # Per-layer scales cancel through ReLU and argmax (no output bias).
    arrays = []
    for param in model.parameters():
        a = param.detach().numpy()
        arrays.extend(np.clip(np.rint(a*7/np.percentile(abs(a), 99)), -7, 7).astype(int).ravel()+8)
    b = np.array(arrays, dtype='B')
    enc = lambda data: base64.b85encode(data).decode()
    return f'''import numpy as n,zlib,base64
b=base64.b85decode
D=zlib.decompress(b('{enc(zlib.compress(d,9))}'))
w=n.frombuffer(b('{enc((b[::2]*16+b[1::2]).tobytes())}'),'B').astype(int)
w=n.stack([w//16,w%16],1).flatten()-8
{FEATURES}def predict(s):return (n.maximum(0,X(s)@w[:-30].reshape(6,49).T)@w[-30:].reshape(5,6).T).argmax(1).tolist()if s else []
'''


def train():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    rows = list(sentences('train'))
    dev = list(sentences('testa'))
    assert sum(len(y) for _, y in rows) == 203621
    model = nn.Sequential(nn.Linear(49, 6, bias=False), nn.ReLU(), nn.Linear(6, 5, bias=False))
    count = 420
    for _ in range(30):
        d = dictionary(rows, count)
        size = len(export(model, d))
        if 1480 <= size < 1500:
            break
        count += round((1490-size)*.45)
    else:
        raise ValueError('Could not fit dictionary in byte budget')
    print('dictionary', count, size)
    x, y = tensors(rows, d)
    opt = torch.optim.Adam(model.parameters(), lr=.018)
    best = 0
    for epoch in range(20):
        for i in torch.randperm(len(y)).split(1024):
            loss = nn.functional.cross_entropy(model(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        src = export(model, d)
        ns = {}
        exec(src, ns)
        hits = sum(a == b for words, labels in dev for a, b in zip(ns['predict'](words), labels, strict=True))
        if hits > best:
            best = hits
            print(epoch, 'validation', hits/sum(len(y) for _, y in dev), flush=True)
            (HERE/'ner_tagger_tiny.py').write_text(src, encoding='ascii')


if __name__ == '__main__':
    train()
