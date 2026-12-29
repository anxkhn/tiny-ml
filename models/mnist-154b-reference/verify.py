from train import HERE, features, load, predict
import numpy as np



def matrix(truth, predicted):
    labels = sorted(set(map(int, truth)))
    counts = [[0] * len(labels) for _ in labels]
    for actual, guess in zip(truth, predicted, strict=True):
        counts[labels.index(int(actual))][labels.index(int(guess))] += 1
    print('True rows, predicted columns:', labels)
    for row in counts:
        print(' '.join(map(str, row)))


def main():
    images, y = load('t10k', 10000)
    x = features(images)
    for name in ('cranmer.py', 'reproduction.py'):
        source = (HERE / name).read_bytes()
        code = source.split(b'"')[1]
        assert len(source) == 154 and len(code) == 57
        program = compile(source, name, 'exec')
        env = {}
        predictions = []
        for image in images:
            env['X'] = image.astype(float)
            exec(program, env)
            predictions.append(env['p'])
        np.testing.assert_array_equal(predictions, predict(x, code))
        hits = np.count_nonzero(predictions == y)
        print(f'{name} test: {hits:,}/{len(y):,} ({hits / len(y):.2%})')
        matrix(y, predictions)


if __name__ == '__main__':
    main()
