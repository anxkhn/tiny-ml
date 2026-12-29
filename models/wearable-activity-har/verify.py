import numpy as np
import train_har as har

def compile_model(code):
    assert all(c == 10 or 32 <= c <= 126 for c in code)
    ns = {}
    exec(code, ns)
    return ns['predict']


def report(name, correct, total):
    print(f'{name}: {correct}/{total} = {100*correct/total:.2f}%', flush=True)



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


def main():
    raw = (har.HERE / 'har_sub1kb.py').read_bytes()
    print('har_sub1kb.py', len(raw), 'bytes')
    predict = compile_model(raw)
    _, _, train_subjects = har.load()
    x, labels, subjects = har.load('test')
    assert set(train_subjects).isdisjoint(subjects)
    pred = np.array(list(map(predict, x)))
    report('UCI HAR official', np.sum(pred == labels+1), len(labels))
    matrix(labels+1, pred)
if __name__ == '__main__':
    main()
