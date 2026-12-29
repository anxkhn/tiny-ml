"""Train sparse quantized classifiers. Run once per task: train_text.py news|yelp."""
import base64
import re
import sys
import zlib
from array import array
import numpy as np
from scipy.sparse import csr_matrix
from corpus import HERE, documents


def features(news, bins):
    idx, ptr, labels = array('i'), [0], []
    for text, label in documents(news, 'train'):
        words = re.findall('[a-z]+', text.lower())
        if news:
            words = [w.rstrip('s')[:6] for w in words]
        else:
            words = [w[:5] for w in words]
        idx.extend({zlib.crc32(w.encode()) % bins for w in words})
        ptr.append(len(idx))
        labels.append(label)
    assert len(labels) == (120000 if news else 560000)
    x = csr_matrix((np.ones(len(idx), 'f'), idx, ptr), shape=(len(labels), bins))
    order = np.random.default_rng(42).permutation(len(labels))
    return x[order], np.array(labels)[order]


def export(codes, bias, levels):
    # Rice-code gaps between nonzero votes, then append class and strength bits.
    classes = len(bias)
    bits = (classes*len(levels)-1).bit_length()
    k = 4
    stem = "w.rstrip('s')[:6]" if classes == 4 else 'w[:5]'
    packed = ''
    prev = -1
    for i in np.flatnonzero(codes):
        gap, prev = i-prev-1, i
        packed += '0'*(gap>>k)+'1'+format(gap%(1<<k),f'0{k}b')+format(codes[i]-1,f'0{bits}b')
    packed += '0'*(-len(packed)%8)
    data = base64.b85encode(int(packed,2).to_bytes(len(packed)//8,'big')).decode()
    return f'''import re,zlib,base64
W={{}}
i=0
for a,b,c in re.findall('(0*)1(.{{{k}}})(.{{{bits}}})',bin(int.from_bytes(b'\\1'+base64.b85decode('{data}'),'big'))[3:]):
 i+=len(a)*{1<<k}+int(b,2)
 W[i]=int(c,2)
 i+=1
def predict(s):
 a={bias.tolist()}
 for i in W.keys()&{{zlib.crc32({stem}.encode())%{len(codes)} for w in re.findall('[a-z]+',s.lower())}}:
  c=W[i];a[c%{classes}]+={levels}[c//{classes}]
 return a.index(max(a))
'''


def fit(x, y, classes, limit, steps, scale):
    target = np.eye(classes, dtype='f')[y]
    freq = np.asarray(x.sum(0)).ravel()
    w = np.zeros((x.shape[1], classes), 'f')
    bias = np.zeros(classes, 'f')
    levels = [1, 2, 4, 7]
    unit = np.array([0]+levels, 'f') * scale
    rows = np.arange(len(w))
    size = 2700 if classes == 4 else 1800
    xt = x.T.tocsr()
    warmup = 15 if classes == 4 else 9
    importance = freq**.65+1 if classes == 4 else freq+5
    for step in range(steps):
        if step < warmup:
            scores = x @ w
        else:
            # Project each centered row onto its nearest single-class vote.
            cls = w.argmax(1)
            peak = w[rows, cls] * classes/(classes-1)
            strength = np.searchsorted((unit[:-1]+unit[1:])/2, peak)
            gain = importance*unit[strength]*(2*peak-unit[strength])
            strength[np.argpartition(-gain, size)[size:]] = 0
            q = np.zeros_like(w)
            q[rows, cls] = unit[strength]
            scores = x @ q
            # Center votes on the training distribution before fitting intercepts.
            shift = scores.mean(0)
            scores -= shift
            codes = np.where(strength, 1+cls+classes*(strength-1), 0)
            intercept = np.rint((bias-shift)/scale*10).astype(int)/10
            source = export(codes, intercept, levels)
            ns = {}
            exec(source, ns)
            assert ns['W'] == {i: codes[i]-1 for i in np.flatnonzero(codes)}
            size = max(100, size+round((limit-len(source)-12)*.75))
            if len(source) < limit:
                yield step, source, np.rint(q/scale), intercept
        scores += bias
        scores -= scores.max(1, keepdims=True)
        p = np.exp(scores)
        err = target - p/p.sum(1, keepdims=True)
        bias += 2*err.mean(0)
        grad = xt @ err
        # Remove the constant component from correlated frequent words.
        grad -= freq[:, None]*err.mean(0)
        lr = (2.5 if classes == 4 else 1.4) if step < warmup else .35
        w += lr*(grad-1.5*w)/(freq[:, None]+15)
        w -= w.mean(1, keepdims=True)


def train(news):
    classes, limit, filename = (4, 4500, 'agnews_tiny.py') if news else (2, 3000, 'sentiment_tiny.py')
    x, y = features(news, 65536 if news else 32768)
    n = len(y)//10
    print(x.shape, x.nnz, flush=True)
    best = -1
    for scale in ([.25, .32, .4] if news else [.32, .48]):
        for step, src, q, bias in fit(x[n:], y[n:], classes, limit, 55 if news else 36, scale):
            acc = ((x[:n] @ q + bias).argmax(1) == y[:n]).mean()
            if acc > best:
                best = acc
                print('validation', scale, step, len(src), acc, flush=True)
                (HERE / filename).write_text(src, encoding='ascii')
    assert best > 0


if __name__ == '__main__':
    assert sys.argv[1] in ('news', 'yelp')
    train(sys.argv[1] == 'news')
