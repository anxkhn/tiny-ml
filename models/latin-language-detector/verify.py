from pathlib import Path
import numpy as np
from data import clean_train, wili
from langid_tiny import lang


def language():
    train,test = clean_train(),wili('test')
    assert {s[:100].lower() for s,_ in train}.isdisjoint(s[:100].lower() for s,_ in test)
    print('WiLI training rows after prefix exclusion:',len(train))
    correct = sum(lang(s)==i for s,i in test)
    short = sum(lang(s[:100])==i for s,i in test)
    print('WiLI full',correct,len(test),correct/len(test),'first 100',short,len(test),short/len(test))
    matrix([i for _,i in test], [lang(s) for s,_ in test])
    print('First 100 characters')
    matrix([i for _,i in test], [lang(s[:100]) for s,_ in test])
    return correct/len(test)>=.95



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


if __name__=='__main__':
    for name,limit in [('langid', 999)]:
        raw = Path(__file__).with_name(name+'_tiny.py').read_bytes()
        print(name,len(raw),'bytes',flush=True)
        assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    assert language(),'benchmark target missed'
