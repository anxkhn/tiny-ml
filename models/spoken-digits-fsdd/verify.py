import numpy as np
import train_fsdd as speech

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
    raw = (speech.HERE / 'speech_999b.py').read_bytes()
    print('speech_999b.py', len(raw), 'bytes')
    predict = compile_model(raw)
    clips, y, speakers, ids = speech.load()
    test, t, voices, held_ids = speech.load(test=True)
    assert ids.min() == 5 and held_ids.max() == 4
    pred = np.array(list(map(predict, test)))
    report('FSDD official', np.sum(pred == t), len(t))
    matrix(t, pred)
    # Each fold trains on 5 x 450 clips. Score the held-out speaker's full
    # 500 clips and separately report the 50 untouched official recordings.
    features = speech.features(clips, speech.SPEC)
    correct = official = 0
    for speaker in np.unique(speakers):
        train = speakers != speaker
        assert train.sum() == 2250 and (voices == speaker).sum() == 50
        code = speech.train(features[train], y[train])
        predict = compile_model(code.encode('ascii'))
        dev = sum(predict(clips[j]) == y[j] for j in np.flatnonzero(~train))
        held = sum(predict(test[j]) == t[j] for j in np.flatnonzero(voices == speaker))
        report(speaker, dev + held, 500)
        correct += dev + held
        official += held
    report('FSDD leave-one-speaker-out', correct, len(y)+len(t))
    report('FSDD leave-one-speaker-out, official clips only', official, len(t))


if __name__ == '__main__':
    main()
