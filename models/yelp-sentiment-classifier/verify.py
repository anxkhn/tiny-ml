"""Score only standalone files. No training modules or cached model state."""
from corpus import HERE, documents


def load(name, limit):
    raw = (HERE/name).read_bytes()
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    ns = {}
    exec(compile(raw, name, 'exec'), ns)
    print(name, len(raw), 'bytes, printable ASCII')
    return ns['predict']


def report(pairs, n, classes):
    matrix = [[0]*classes for _ in range(classes)]
    for y, pred in pairs:
        assert 0 <= pred < classes and 0 <= y < classes
        matrix[y][pred] += 1
    assert sum(map(sum, matrix)) == n
    hits = sum(matrix[i][i] for i in range(classes))
    print(f'{hits}/{n} accuracy = micro-F1 {hits/n:.6%}')
    if classes != 4:
        tp = hits - matrix[0][0]
        denom = 2*n - sum(matrix[0]) - sum(row[0] for row in matrix)
        print('Positive' if classes == 2 else 'Entity-only token', f'F1 {2*tp/denom:.6%}')
    print('Gold rows, predicted columns:', matrix)


def main():
    sentiment = load('sentiment_tiny.py', 3000)
    print('Yelp Polarity: negative, positive')
    report(((y, sentiment(s)) for s, y in documents(False, 'test')), 38000, 2)


if __name__ == '__main__':
    main()
