from sklearn.metrics import confusion_matrix
from importlib import import_module

import numpy as np
from PIL import Image, ImageDraw
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier


from common import HERE, digits


def model(name, limit=900):
    raw = (HERE / (name + "_tiny.py")).read_bytes()
    assert len(raw) < limit and all(c == 10 or 32 <= c <= 126 for c in raw)
    print(name, len(raw), "bytes")
    return import_module(name + "_tiny")


def score(name, y, pred):
    print(confusion_matrix(y, pred).tolist())
    hits = np.count_nonzero(pred == y)
    print(
        f"{name}: {hits}/{len(y)} = {hits / len(y):.6%}, macro-F1 {f1_score(y, pred, average='macro'):.8f}"
    )
    return hits / len(y)


def plot(z, y):
    image = Image.new("RGB", (1200, 1000), "white")
    draw = ImageDraw.Draw(image)
    palette = [
        "#165baa",
        "#c13b26",
        "#00816b",
        "#8250ba",
        "#b26b00",
        "#c73780",
        "#398317",
        "#74503c",
        "#0086ad",
        "#39435b",
    ]
    draw.text(
        (46, 30), "Optical Digits  /  Parametric UMAP", fill="#18232c", font_size=34
    )
    for i, color in enumerate(palette):
        x = 80 + 110 * i
        draw.ellipse((x - 10, 930, x + 10, 950), fill=color)
        draw.text((x + 18, 926), str(i), fill="#18232c", font_size=24)
    scale = min(np.array([1070, 750]) / np.ptp(z, axis=0))
    for (x, v), label in zip((z - (z.min(0) + z.max(0)) / 2) * scale + [600, 495], y):
        draw.ellipse((x - 6, v - 6, x + 6, v + 6), fill=palette[label], outline="white")
    image.save(HERE / "umap_2d.png")


def main():
    x, t, y, u = digits()
    print("Optical Digits", len(x), len(t))
    project = model("parametric_umap").project
    a, b = project(x), project(t)
    assert b.shape == (len(t), 2) and np.isfinite(b).all()
    plot(b, u)
    pca = PCA(2, svd_solver="full").fit(x)
    for name, train, test in [
        ("UMAP", a, b),
        ("PCA", pca.transform(x), pca.transform(t)),
    ]:
        accuracy = score(name, u, KNeighborsClassifier(5).fit(train, y).predict(test))
        trust = trustworthiness(t, test, n_neighbors=5)
        print(name, "test trustworthiness@5", trust)
        if name == "UMAP":
            assert accuracy >= 0.94 and trust > 0.92


if __name__ == '__main__':
    main()
