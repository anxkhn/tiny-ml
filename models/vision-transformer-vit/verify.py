import numpy as np
from data import HERE, mnist
from sklearn.metrics import confusion_matrix
from vit_tiny import predict

if __name__ == '__main__':
    raw = (HERE/'vit_tiny.py').read_bytes()
    print(len(raw), 'bytes')
    assert len(raw) < 2500 and all(b==10 or 32<=b<=126 for b in raw)
    images,labels = mnist('t10k')
    assert len(images)==len(labels)==10000
    pred = np.concatenate([predict(x) for x in np.array_split(images,100)])
    correct = pred == labels
    print(confusion_matrix(labels, pred).tolist())
    print(f'MNIST {correct.sum()}/{len(labels)}: {correct.mean():.2%}')
