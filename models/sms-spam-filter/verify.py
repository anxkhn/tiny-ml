from pathlib import Path
import numpy as np
from data import sms
from sms_spam_tiny import spam


def messages():
    train,test,_,truth = sms()
    assert len(set(train+test))==len(train)+len(test)
    y = np.array(truth)
    pred = np.array(list(map(spam,test)))
    tp,fp,fn,tn = (int(sum(a&b)) for a,b in [(y,pred),(~y,pred),(y,~pred),(~y,~pred)])
    acc = (tp+tn)/len(test)
    f1 = 2*tp/(2*tp+fp+fn)
    print('SMS train/test',len(train),len(test),'TP FP FN TN',tp,fp,fn,tn,'accuracy',acc,'spam F1',f1)
    matrix(y, pred)
    return acc>=.97 and f1>=.90



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


if __name__=='__main__':
    for name,limit in [('sms_spam', 512)]:
        raw = Path(__file__).with_name(name+'_tiny.py').read_bytes()
        print(name,len(raw),'bytes',flush=True)
        assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    assert messages(),'benchmark target missed'
