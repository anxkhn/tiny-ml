from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from tasks import ROOT, split, np


def fit(bank):
    x, _, y, _ = split(bank)
    if bank:
        x = PolynomialFeatures(2, include_bias=False).fit_transform(x)
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=100 if bank else 1, tol=1e-9).fit(
        scaler.transform(x), y
    )
    w = model.coef_[0] / scaler.scale_
    bias = model.intercept_[0] - w @ scaler.mean_
    # Minimize score distortion on training rows under a source budget.
    best = np.inf
    for scale in np.geomspace(0.01, 10000, 400):
        for digits in range(1, 5):
            a = [
                f"{t:.{digits}g}" if abs(t) < 1 else str(int(round(t)))
                for t in w * scale
            ]
            a = [s.replace("0.", ".").replace("e-0", "e-") for s in a]
            b = round(-bias * scale)
            if bank:
                terms = [
                    "a",
                    "b",
                    "c",
                    "d",
                    "a*a",
                    "a*b",
                    "a*c",
                    "a*d",
                    "b*b",
                    "b*c",
                    "b*d",
                    "c*c",
                    "c*d",
                    "d*d",
                ]
                expr = "+".join(
                    f"{t}*{v}" for t, v in zip(a, terms) if float(t)
                ).replace("+-", "-")
                code = f"def f(x):a,b,c,d=x;return {expr}>{b}\n"
            else:
                code = (
                    f"def f(x):return sum(i*j for i,j in zip(x,[{','.join(a)}]))>{b}\n"
                )
            if len(code) >= (150 if bank else 200):
                continue
            err = np.mean(
                (x @ (np.array(a, float) / scale - w) - b / scale - bias) ** 2
            )
            if err < best:
                best, source = err, code
    print(len(source), best, source)
    (ROOT / ("banknote_tiny.py" if bank else "cancer_tiny.py")).write_text(source)


if __name__ == "__main__":
    fit(False)
