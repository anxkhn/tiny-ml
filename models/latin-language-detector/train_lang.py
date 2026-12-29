from collections import Counter
from pathlib import Path
import numpy as np
from data import clean_train


def grams(s):
    s = ''.join(c if c.isascii() else chr(65+ord(c)%26) for c in s.lower())
    return {g:s.count(g) for g in {a+b for a,b in zip(s,s[1:]) if a in chars and b in chars}}


chars = ' abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
rows = clean_train()
docs = [grams(s) for s,_ in rows]
y = np.array([i for _,i in rows])
vocab = sorted(k for k,n in Counter(g for d in docs[:4000] for g in d).items() if n>=12)
X = np.array([[min(d.get(g,0),2) for d in docs] for g in vocab],np.float32)
print(X.shape,flush=True)


def train(n):
    scores = np.zeros((10,len(y)),np.float32)
    model = [[] for _ in range(10)]
    # Choose one unit-weight bigram per class and round, minimizing
    # multiclass exponential loss against the current nine competitors.
    for r in range(24):
        target = scores.copy()
        target[y,np.arange(len(y))] -= 100
        margin = scores[y,np.arange(len(y))]-target.max(0)
        weights = np.exp(-.33*margin.clip(-3,8))
        grad = np.exp((target-target.max(0))*1.2)
        grad /= grad.sum(0)
        grad[y,np.arange(len(y))] = -0.65
        gain = (grad[:,:n]*weights[:n])@X[:,:n].T
        for i in range(10):
            gain[i,model[i]] = np.inf
            j = gain[i].argmin()
            model[i].append(j)
            scores[i] += X[j]
    code = '|'.join(''.join(vocab[j] for j in m) for m in model)
    src = f"import re\ndef lang(s):\n s=''.join(c if c.isascii()else chr(65+ord(c)%26)for c in s.lower())\n return max(range(10),key=lambda i:sum(min(2,s.count(g))for g in re.findall('..','{code}'.split('|')[i])))\n"
    if n==len(rows):
        Path(__file__).with_name('langid_tiny.py').write_text(src)
    else:
        print('validation',(scores.argmax(0)==y)[n:].mean())


train(4000)
train(len(rows))
