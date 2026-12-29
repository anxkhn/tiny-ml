"""Render embedded examples from the frozen exports. Run with the training venv.

python tools/render_visuals.py [slug ...]
TINY_CACHE points to the tiny-classifiers checkout (including demos/21_ml_algorithms/data).
TINY_APP points to the site app directory containing models.json. No training required.
"""

import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.getenv("TINY_CACHE", ROOT.with_name("tiny-classifiers"))).resolve()
APP = Path(
    os.getenv("TINY_APP", Path.home() / "labs/labs.anaskhan.me/site/projects/tiny-ml/app")
).resolve()
BG, BLACK, FG, A, G, R, M = "#131315", "#000000", "#f2f2f4", "#ff5400", "#22c55e", "#ef4444", "#b5b5c0"
BLUE = "#69c8ff"
COLORS = [A, BLUE, "#e1bcff", "#ffda71", "#53e2c3", "#f794be", "#9faeff", "#b6e681", "#c29871", FG]
S = 2


@lru_cache(None)
def font(size, style):
    name = {"bold": "Arial Bold.ttf", "mono": "Menlo.ttc", "regular": "Arial.ttf"}[style]
    for path in [
        Path("/System/Library/Fonts/Supplemental") / name,
        Path("/System/Library/Fonts") / name,
    ]:
        if path.exists():
            return ImageFont.truetype(str(path), size * S)
    return ImageFont.truetype(
        {"bold": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf", "regular": "DejaVuSans.ttf"}[
            style
        ],
        size * S,
    )


def text(x, y, value, size=24, color=FG, style="bold", width=1100, anchor="lm"):
    value = str(value)
    while font(size, style).getlength(value) > width * S:
        size -= 1
    assert size >= 14, (value, size)
    d.text((S * x, S * y), value, font=font(size, style), fill=color, anchor=anchor)


def box(x, y, w, h, fill=BLACK, stroke=None, r=12):
    d.rounded_rectangle((x * S, y * S, (x + w) * S, (y + h) * S), r * S, fill, stroke, 2 * S)


def line(points, color=FG, w=2):
    d.line([(float(x) * S, float(y) * S) for x, y in points], color, round(w * S), joint="curve")


def dot(x, y, c, r=4):
    d.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=c)


def paste(a, x, y, side, method=Image.Resampling.NEAREST):
    im = Image.fromarray(np.clip(a, 0, 255).astype("uint8")).resize((side, side), method)
    photos.append((im, (x, y)))


def header(tag, caption):
    box(40, 29, 23, 5, A, r=2)
    text(76, 32, tag.upper(), 18, A, "mono", 830)
    text(1160, 32, f"{source.stat().st_size:,} B", 19, M, "mono", 200, "rm")
    text(39, 85, title, 43)
    text(40, 134, caption, 22, M, "regular")


def vision():
    labels = list(map(str, range(10)))
    base = None
    if k == "fashion":
        x = v.load("images-idx3", "bef4ecab320f06d8554ea6380940ec79", (2051, 10000, 28, 28))
        y = v.load("labels-idx1", "bb300cfdad3c16e7a12a480ee83cd310", (2049, 10000))
        labels = v.NAMES
    elif k == "kmnist":
        x, y = [np.load(v.DATA / f"kmnist-test-{s}.npz")["arr_0"] for s in ("imgs", "labels")]
        labels = ["o", "ki", "su", "tsu", "na", "ha", "ma", "ya", "re", "wo"]
    elif k in ("sign", "eurosat"):
        x, y = v.load("sign_lang" if k == "sign" else k, "test")
        labels = (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if k == "sign"
            else [
                "Annual crop",
                "Forest",
                "Vegetation",
                "Highway",
                "Industrial",
                "Pasture",
                "Permanent crop",
                "Residential",
                "River",
                "Sea / lake",
            ]
        )
    elif k == "bloodmnist":
        with v.train_blood.dataset() as data:
            x, y = data["test_images"], data["test_labels"].ravel()
        labels = [
            "Basophil",
            "Eosinophil",
            "Erythroblast",
            "Immature-gran.",
            "Lymphocyte",
            "Monocyte",
            "Neutrophil",
            "Platelet",
        ]
    elif k == "mnist":
        x, y = v.load("t10k", 10000)
    else:
        x, y = v.mnist("t10k")
    x, y = x[:512], y[:512].astype(int)
    if k == "mnist":
        program = compile(source.read_bytes(), source.name, "exec")
        p = []
        for a in x:
            env = {"X": a.astype(float)}
            exec(program, env)  # noqa: S102 - the local Cranmer export reads X and sets p
            p.append(env["p"])
    elif k == "lora":
        with np.load("base_model.npz") as archive:
            w, h, b, out, c = [a.astype(float) for a in archive.values()]
        x = x[:, 2:26, 2:26].reshape(-1, 12, 2, 12, 2).mean((2, 4)) / 255
        z = np.roll(x[:, ::-1, ::-1], (2, 2), (1, 2))

        def head(f):
            return (np.maximum(f.reshape(len(y), -1) @ h.T + b, 0) @ out.T + c).argmax(1)

        base, p = head(w @ z @ w.T), head(m.apply_lora(w, z))
        x = z * 255
    elif k == "clip":
        p = (m.encode_image(x) @ np.stack(list(map(m.encode_text, v.PROMPTS))).T).argmax(1)
    elif k == "kmnist":
        p = list(map(m.predict, x))
    else:
        p = np.concatenate([m.predict(a) for a in np.split(x, 8)])
    p = np.asarray(p).astype(int)
    assert p.shape == y.shape
    ok = p == y
    if base is not None:
        ok &= base != y
    ids = [np.flatnonzero(ok & (y == i))[0] for i in np.unique(y[ok])][:8]
    if base is None and (~ok).any():
        ids[-1] = np.flatnonzero(~ok)[0]
    assert len(ids) == 8
    caption = "True label  /  prediction     ·     Selected test images     ·     Red marks an error"
    if base is not None:
        caption = "True digit  /  frozen base  /  +279 B LoRA     ·     Rotated and shifted test digits corrected by the adapter"
    header("Held-out images", caption)
    for j, i in enumerate(ids):
        a, b = 40 + 284 * (j % 4), 171 + 243 * (j // 4)
        color = G if ok[i] else R
        box(a, b, 268, 225, BLACK, color)
        paste(x[i], a + 51, b + 10, 166)
        if base is None:
            text(a + 120, b + 201, labels[y[i]], 21, FG, "bold", 113, "rm")
            text(a + 134, b + 201, "/", 20, M, "mono", 20, "mm")
        else:
            text(a + 54, b + 201, y[i], 21)
            text(a + 134, b + 201, f"/  {base[i]}  /", 21, R, "mono", 120, "mm")
        text(a + (148 if base is None else 199), b + 201, labels[p[i]], 21, color, "bold", 113)


def restoration():
    path = v.DATA / "Set5/image_SRF_2/img_004_SRF_2_HR.png"
    im = v.gray(path)
    x = im.astype(float)
    score = v.scorer(x)
    if k == "srcnn":
        lr = v.down(im)
        a, b = [
            np.asarray(Image.fromarray(lr).resize(im.shape[::-1], method))
            for method in (Image.Resampling.NEAREST, Image.Resampling.BICUBIC)
        ]
        images = [a, b, m.predict(lr)]
        names = ["Low-res · nearest 2x", "Bicubic", "SRCNN"]
    else:
        rng = np.random.default_rng(42)
        for i in range(1, 5):
            noise = rng.normal(0, 25, v.gray(path.with_name(f"img_{i:03}_SRF_2_HR.png")).shape)
        a = x + noise

        def wiener(n):
            mu = v.uniform_filter(a, n)
            var = v.uniform_filter(a * a, n) - mu * mu
            return (mu + (a - mu) * (1 - 625 / np.maximum(var, 625))).clip(0, 255)

        n, b = max(((n, wiener(n)) for n in range(3, 16, 2)), key=lambda item: score(item[1])[0])
        images = [a, b, m.predict(a)]
        names = ["Noisy input", f"Wiener · {n} x {n}", "DnCNN"]
    header(
        "Set5   /   image 004",
        "Matched center crop     ·     PSNR and SSIM measured on the full grayscale frame",
    )
    for j, (a, name) in enumerate(zip(images, names)):
        left = 40 + j * 378
        box(left, 171, 364, 475)
        text(left + 18, 207, name, 25, A if j == 2 else FG)
        h, w = np.array(a.shape) // 2
        paste(a[h - 54 : h + 54, w - 54 : w + 54], left + 14, 236, 336, Image.Resampling.NEAREST)
        psnr, ssim = score(a)
        text(left + 182, 610, f"{psnr:.3f} dB  /  {ssim:.5f} SSIM", 20, FG, "mono", 338, "mm")


def chart(series, xlabel, ylabel, top=170, height=476):
    box(40, top, 1120, height)
    text(64, top + 30, ylabel, 20)
    text(637, top + height - 29, xlabel, 18, M, "mono", 430, "mm")
    right = 1136
    for name, _, _, color, *_ in reversed(series):
        if not name:
            continue
        text(right, top + 30, name, 18, FG, "regular", 240, "rm")
        right -= min(240, font(18, "regular").getlength(name) / S) + 16
        dot(right, top + 30, color, 5)
        right -= 26
    xy = np.concatenate([np.column_stack([x, y]) for _, x, y, *_ in series])
    lo, hi = np.nanmin(xy, 0), np.nanmax(xy, 0)
    dist = np.maximum(hi - lo, 1e-12)
    for t in np.linspace(0, 1, 3 if height < 300 else 5):
        y = top + height - 66 - t * (height - 133)
        line([(149, y), (1125, y)], "#242429", 1)
        text(133, y, f"{lo[1] + t * dist[1]:.3g}", 16, M, "mono", 87, "rm")
    text(149, top + height - 29, f"{lo[0]:.3g}", 16, M, "mono")
    text(1125, top + height - 29, f"{hi[0]:.4g}", 16, M, "mono", 110, "rm")
    for _, x, y, color, *mode in series:
        pts = (np.column_stack([x, y]) - lo) / dist * [976, 133 - height] + [149, top + height - 66]
        if mode:
            for a, b in pts[np.isfinite(pts).all(1)]:
                dot(a, b, color, mode[0])
        else:
            line(pts, color, 2.5)


def compare(x, y, p, axis, label, tag):
    header(tag, f"{label}     ·     Root mean square error  {np.mean((y - p) ** 2) ** 0.5:.5g}")
    chart(
        [("Reference", x, y, BLUE), ("Prediction", x, p, A), ("", x[::6], y[::6], BLUE, 3)],
        axis,
        "Solution",
        170,
        268,
    )
    chart([("Prediction minus reference", x, p - y, A)], axis, "Residual", 451, 200)


def physics():
    if k == "pinn":
        x, t, y = v.spectral()
        compare(
            x,
            y[49],
            m.predict(x, t)[49],
            "Position x",
            "Burgers equation at t = 0.50",
            "Spectral reference",
        )
    elif k == "kan":
        x, y = np.random.default_rng(20261230).uniform(-1, 1, (2, 100000))
        idx = np.flatnonzero(abs(y - 0.5) < 0.002)
        idx = idx[np.argsort(x[idx])]
        x, y = x[idx], y[idx]
        compare(
            x,
            (x + y) / (1 + x * y),
            m.predict(x, y),
            "Velocity x / c",
            "Velocity addition, second velocity within 0.002 of 0.5c",
            "Feynman I.16.6",
        )
    else:
        z = np.random.default_rng(2026).uniform(-2, 2, (64, 2))
        y = v.simulate(z, 2 * v.STEPS)[1:, 0, 0]
        pred = []
        for _ in y:
            z = m.step(z)
            pred.append(z[0, 0])
        compare(
            np.arange(1, len(y) + 1),
            y,
            np.array(pred),
            "Integration step",
            "Position from the first held-out initial state",
            "Van der Pol oscillator",
        )


def policy():
    if k == "rocket":
        paths = []
        for seed in range(1000, 1010):
            points = []

            def act(s, points=points):
                points.append(s[:2])
                return m.act(s)

            _, speed, _ = v.landing(act, seed)
            paths.append(
                (
                    f"Seed {seed} · {speed:.2f} m/s at contact" if seed == 1009 else "",
                    *np.array(points).T,
                    A if seed == 1009 else "#567d97",
                )
            )
        header(
            "Wind disturbance",
            "Ten test flights     ·     Positions sampled at each thrust command     ·     Target at (0, 0)",
        )
        chart(paths, "Horizontal offset (m)", "Altitude (m)")
    elif slug.startswith("neural-kalman"):
        truth, z = v.batch([1000])
        p = m.track(z)
        header(
            "Tracking   /   seed 1000",
            f"Position RMSE     ·     Observed fixes {v.rmse(truth, z):.2f}     /     Neural tracker {v.rmse(truth, p):.2f} over all steps",
        )
        chart(
            [
                ("Sensor", *z[:, 0].T, "#696975", 3),
                ("True path", *truth[:, 0].T, BLUE),
                ("Estimate", *p[:, 0].T, A),
            ],
            "Position x",
            "Position y",
        )
    else:
        env_id, label = {
            "cartpole": ("CartPole-v1", "Pole angle (rad)"),
            "mountaincar": ("MountainCarContinuous-v0", "Car position"),
            "acrobot": ("Acrobot-v1", "Tip height"),
            "pendulum": ("Pendulum-v1", "Upright alignment (cosine)"),
        }[k]
        env = v.gym.make(env_id)
        series = []
        for i in range(3):
            obs, _ = env.reset(seed=1000 + i)
            states = [obs]
            total = 0
            while True:
                a = m.act(obs)
                if k in ("pendulum", "mountaincar"):
                    a = np.array([a], dtype=np.float32)
                obs, reward, done, truncated, _ = env.step(a)
                states.append(obs)
                total += reward
                if done or truncated:
                    break
            s = np.array(states).T
            y = (
                s[2]
                if k == "cartpole"
                else -s[0] - s[0] * s[2] + s[1] * s[3]
                if k == "acrobot"
                else s[0]
            )
            series.append((f"{1000 + i}  /  {total:.1f}", np.arange(len(y)), y, COLORS[i]))
        env.close()
        header(env_id, "Three test episodes     ·     Legend shows the reset seed and total reward")
        chart(series, "Simulation step", label)


def signals():
    names = []
    if k == "ecg":
        samples, y = v.ecg(test=True)
        for i in [0, 1]:
            a = next(a for a, t in zip(samples, y) if t == i and m.predict(a) == i)
            z = np.clip(m.w @ a, [-11.51, -3.94, -3.42], [-8.97, 4.42, 2.21])
            recon = z @ m.w
            assert np.isclose(((a - recon) ** 2).sum(), m.score(a))
            names.append(
                (f"{('Normal', 'Anomaly')[int(m.predict(a))]}   /   error {m.score(a):.2f}", a, recon)
            )
        header(
            "ECG5000",
            "Test heartbeats     ·     Squared reconstruction error above 45.63592 triggers an anomaly flag",
        )
    elif k == "wearable":
        x, y, subjects = v.har.load("test")
        classes = ["Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Lying down"]
        header(
            "UCI HAR",
            "First 48 sensor features from two test windows     ·     Bars show signed, normalized values",
        )
        for j, t in enumerate([0, 5]):
            i = np.flatnonzero(y == t)[0]
            p = int(m.predict(x[i])) - 1
            top = 170 + j * 245
            box(40, top, 1120, 230)
            text(66, top + 32, f"Subject {subjects[i]:.0f}   /   {classes[t]}", 23)
            text(1130, top + 32, f"Predicted: {classes[p]}", 22, G if t == p else R, anchor="rm")
            line([(67, top + 132), (1133, top + 132)], M, 1)
            for idx, h in enumerate(x[i, :48]):
                box(
                    72 + idx * 22, top + 132 - max(0, h) * 76, 15, abs(h) * 76, A if h > 0 else BLUE, r=2
                )
        return
    elif k == "spoken":
        clips, y, voices, _ = v.speech.load(test=True)
        header(
            "FSDD   /   held-out recordings",
            "Waveform amplitude     ·     Each recording plays at 8,000 samples per second",
        )
        for t in (2, 7):
            i = np.flatnonzero(y == t)[0]
            a = clips[i]
            names.append((f"{voices[i]}   /   digit {t}   /   predicted {m.predict(a)}", a, None))
    elif k == "musical":
        header(
            "Test tones   /   8 kHz",
            "First 40 ms of each noisy tone     ·     Pitch estimated from the full 400 ms recording",
        )
        for i in (0, 1):
            a, note, _, snr = v.tone(i, test=True)
            names.append(
                (
                    f"MIDI {note:.2f}   /   predicted {m.pitch(a):.2f}   /   {snr:.1f} dB SNR",
                    a[:320],
                    None,
                )
            )
    else:
        clean, a = next(iter(v.speech(test=True)))
        header(
            "FSDD   /   speech restoration",
            "Signal-to-noise ratio against the clean recording     ·     Same test clip before and after filtering",
        )
        for name, b in [("Noisy input", a), ("Neural output", m.denoise(a))]:
            names.append((f"{name}   /   {v.metrics(clean, b)[0]:.2f} dB", b, None))
    for j, (name, a, b) in enumerate(names):
        x = np.arange(len(a))
        series = [("Signal" if b is not None else "", x, a, BLUE if not j else A)]
        if b is not None:
            series = [("ECG", x, a, BLUE), ("Reconstruction", x, b, A)]
        chart(series, "Sample", name, 170 + 245 * j, 231)


def scatter():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    if k in ("banknote", "breast"):
        train, x, _, y = v.split(k == "banknote")
        labels = ["Class 0", "Class 1"] if k == "banknote" else ["Malignant", "Benign"]
    elif k in ("kepler", "pulsar"):
        train, _, x, y = getattr(v, k)()
        labels = ["False positive", "Confirmed"] if k == "kepler" else ["Other", "Pulsar"]
    elif k in ("rff", "bonsai"):
        train, x, _, y = v.digits(True)
        labels = [f"Digit {i}" for i in range(10)]
    elif k == "micro":
        x, y = v.shuttle(True)
        train, _ = v.shuttle(False)
        labels = ["Other", "Rad Flow"]
    else:
        train, x, _, y = v.split()
        labels = v.LABELS

    def predict(rows):
        if k in ("rff", "bonsai"):
            return np.concatenate([m.predict(a) for a in np.array_split(rows, 16)])
        if k == "kepler":
            return (m.f(rows) > 0).astype(int)
        fn = getattr(m, "f", None) or m.predict
        scores = np.array(list(map(fn, rows.tolist())))
        return (scores > 0).astype(int) if k == "pulsar" else scores.astype(int)

    p = predict(x)
    assert p.shape == y.shape and (p == y).mean() > 0.7
    if k == "sdss":
        xy = np.column_stack((x[:, 0] - x[:, 1], x[:, 1] - x[:, 2]))
        axes = "u - g   /   g - r"
        note = "SDSS colors"
        bounds = None
    else:
        # The backdrop is a slice, while the markers use the full feature vectors.
        if k == "kepler":
            train, x = np.log1p(np.abs(train)), np.log1p(np.abs(x))
        med = np.nanmedian(train, axis=0)
        train = np.where(np.isfinite(train), train, med)
        scale = StandardScaler().fit(train)
        proj = PCA(2, svd_solver="full").fit(scale.transform(train))
        xy = proj.transform(scale.transform(np.where(np.isfinite(x), x, med)))
        axes = "PC1   /   PC2"
        note = "Shading: model on the PCA plane"
        bounds = True
    low, high = np.percentile(xy, [0.5, 99.5], axis=0) if len(x) > 500 else (xy.min(0), xy.max(0))
    margin = np.maximum(0.08 * (high - low), 0.01)
    low -= margin
    high += margin
    keep = ((xy >= low) & (xy <= high)).all(1)
    header(
        "Test split   /   " + axes,
        f"{note}     ·     Dots: true class     ·     Red rings: errors on full inputs     ·     {keep.sum():,} points in view",
    )
    box(40, 170, 808, 476)
    box(866, 170, 294, 476)
    left, top, w, h = 125, 199, 690, 386
    if bounds:
        gx, gy = np.meshgrid(np.linspace(low[0], high[0], 180), np.linspace(high[1], low[1], 104))
        rows = scale.inverse_transform(proj.inverse_transform(np.c_[gx.ravel(), gy.ravel()]))
        if k == "kepler":
            rows = np.expm1(rows).clip(1e-6)
        palette = np.array([[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in COLORS])
        bg = Image.fromarray((palette[predict(rows)].reshape(*gx.shape, 3) * 0.15).astype("uint8"))
        canvas.paste(bg.resize((w * S, h * S), Image.Resampling.NEAREST), (left * S, top * S))
    for t in np.linspace(0, 1, 5):
        a, b = left + w * t, top + h * (1 - t)
        line([(a, top), (a, top + h)], "#303036", 1)
        line([(left, b), (left + w, b)], "#303036", 1)
        u, l = low + t * (high - low)
        text(a, 615, f"{u:.2f}", 16, M, "mono", 79, "mm")
        text(114, b, f"{l:.2f}", 16, M, "mono", 70, "rm")
    pts = (xy - low) / (high - low) * [w, -h] + [left, top + h]
    r = 6 if len(y) < 140 else 3
    for i in np.flatnonzero(keep):
        dot(*pts[i], COLORS[int(y[i])], r)
    for i in np.flatnonzero(keep & (y != p)):
        a, b = pts[i]
        radius = r + 3
        d.ellipse(
            ((a - radius) * S, (b - radius) * S, (a + radius) * S, (b + radius) * S),
            outline=R,
            width=2 * S,
        )
    text(893, 210, f"{(y == p).mean():.2%}", 38, FG)
    text(894, 252, f"{(p == y).sum():,} / {len(y):,} correct", 18, M, "mono", 242)
    line([(893, 281), (1133, 281)], "#36363c", 1)
    for j, label in enumerate(labels):
        b = 312 + j * min(54, 315 / max(1, len(labels) - 1))
        dot(901, b, COLORS[j], 6)
        text(921, b, label, 20, FG, "regular", 144)
        text(1131, b, f"{(y == j).sum():,}", 17, M, "mono", 67, "rm")


def trace(fn, *args):
    """Read actual intermediate values without modifying the export."""
    frames = []

    def collect(frame, event, value):
        if frame.f_code is fn.__code__ and event in ("line", "return"):
            frames.append(frame.f_locals.copy())
        return collect

    before = sys.gettrace()
    sys.settrace(collect)
    try:
        return fn(*args), frames
    finally:
        sys.settrace(before)


def sketch(x, y, w, h, color, rng):
    # Rounded outline with two independent, slightly uneven pen passes.
    box(x, y, w, h, r=18)
    for weight in (2, 1):
        points = []
        for i, (a, b) in enumerate(((w - 18, 18), (w - 18, h - 18), (18, h - 18), (18, 18))):
            for angle in np.linspace(i - 1, i, 9) * np.pi / 2:
                points.append(
                    (
                        x + a + 18 * np.cos(angle) + rng.uniform(-1, 1),
                        y + b + 18 * np.sin(angle) + rng.uniform(-1, 1),
                    )
                )
        line(points + [points[0]], color, weight)


def diagram(tag, caption, inputs, layer, rows, result, detail, *, correct=True, bars=None, board=None):
    header(tag, caption)
    rng = random.Random(91)
    for j, (left, name) in enumerate([(41, "Input"), (441, layer), (841, "Output")]):
        sketch(left, 201, 318, 392, A if j == 1 else "#8d8d9a", rng)
        text(left + 24, 249, f"0{j + 1}", 18, A, "mono")
        text(left + 67, 249, name, 24, FG, "bold", 236)
        line([(left + 24, 281), (left + 168, 279), (left + 295, 281)], "#424248", 1.5)
        if j < 2:
            x = left + 327
            for _ in range(2):
                offset = rng.uniform(-2, 2)
                line([(x, 400), (x + 30, 397 + offset), (x + 63, 401), (x + 46, 387 + offset)], A, 2.5)
                line([(x + 63, 401), (x + 44, 413 + offset)], A, 2.5)

    def lines(cx, items, sz=23, style="mono", color=FG, center=428):
        assert 0 < len(items) <= 8, items
        step = min(45, 248 / max(1, len(items) - 1))
        for i, s in enumerate(items):
            text(cx, center + (i - (len(items) - 1) / 2) * step, s, sz, color, style, 274, "mm")

    if board is not None:
        for i in (1, 2):
            line([(95 + 70 * i, 322), (96 + 70 * i, 533)], M)
            line([(95, 322 + 70 * i), (305, 323 + 70 * i)], M)
        for i, t in enumerate(board):
            text(
                130 + 70 * (i % 3),
                357 + 70 * (i // 3),
                {0: "", 1: "X", -1: "O"}[t],
                40,
                BLUE if t < 0 else FG,
                anchor="mm",
            )
    elif isinstance(inputs, str):
        lines(200, textwrap.wrap(inputs, 21)[:8], 25, "regular")
    else:
        lines(200, inputs)
    if bars is not None:
        peak = max(abs(value) for _, value in bars) or 1
        for i, (name, value) in enumerate(bars):
            y = 425 + (i - (len(bars) - 1) / 2) * min(52, 240 / len(bars))
            text(465, y, name, 17, FG, "mono", 95)
            box(566, y - 5, 92, 10, "#28282e", r=3)
            box(566, y - 5, max(1, 92 * abs(value) / peak), 10, A if value >= 0 else BLUE, r=3)
            text(736, y, f"{value:.3g}", 17, FG, "mono", 74, "rm")
    else:
        lines(600, rows, 21, "mono", FG)
    lines(1000, textwrap.wrap(str(result), 17), 36, "bold", G if correct else R, 390)
    lines(1000, textwrap.wrap(detail, 23), 19, "regular", M, 516)


def memory():
    if k == "transformer":
        keys, values, q, y = v.associations(np.random.default_rng(970), 2100, 5, True)
        pairs = np.stack((keys[0], values[0]), 1)
        out, frames = trace(m.f, [*pairs.ravel(), q[0]])
        att = frames[-1]["a"]
        att /= att.sum()
        diagram(
            "Associative recall",
            f"Query key {q[0]}     ·     Softmax weights over five unseen key-value pairs",
            [f"Key {a}  :  {b}" for a, b in pairs],
            "Attention",
            [],
            f"Value {out}",
            f"Expected {y[0]}",
            correct=out == y[0],
            bars=list(zip([f"Key {a}" for a in keys[0]], att)),
        )
    elif k == "mamba":
        x, y = v.streams(np.random.default_rng(971), 2000, 64)
        out, frames = trace(m.f, x[0].tolist())
        state = frames[-1]["h"]
        pos = x[0].argmax()
        diagram(
            "Selective recall",
            f"Token {x[0, pos]} at position {pos + 1} marks the payload     ·     State after all 64 tokens",
            [" ".join(map(str, row)) for row in x[0].reshape(8, 8)],
            "Final state",
            [],
            f"Class {out}",
            f"Expected {y[0]}",
            correct=out == y[0],
            bars=[(f"h[{i}]", a) for i, a in enumerate(state)],
        )
    elif k == "bpe":
        s = next(
            w
            for row in v.english("test")
            for w in row.split()
            if w.isascii() and w.isalpha() and 8 <= len(w) <= 13 and len(m.encode(w)) <= 6
        )
        ids = m.encode(s)
        assert m.decode(ids) == s
        seq = s
        merges = []
        for i, pair in enumerate(m.P, 256):
            if pair in seq:
                merges.append(f"{ord(pair[0])} + {ord(pair[1])} = {i}")
                seq = seq.replace(pair, chr(i))
        assert ids == list(map(ord, seq))
        diagram(
            "WiLI   /   English",
            "A word from a test paragraph     ·     Merge rules in rank order     ·     Decoded text matches the input",
            [s, f"{len(s)} bytes"],
            "Token merges",
            merges,
            " ".join(map(str, ids)),
            f"{len(ids)} token IDs",
        )
    elif k == "microgpt":
        _, test = v.corpus()
        for i in range(12, 1000):
            s = test[i - 12 : i]
            if "\n" in s or not test[i].isalpha():
                continue
            p = m.s(m.model(np.array([list(map(m.C.index, s))]))[0, -1])
            if m.C[p.argmax()] == test[i]:
                break
        diagram(
            "Tiny Shakespeare",
            "Next character from a held-out 12-character context     ·     Five highest softmax probabilities",
            [repr(s)],
            "Next token",
            [],
            repr(m.C[p.argmax()]),
            f"Text continues with {test[i]!r}",
            bars=[(repr(m.C[j]), p[j]) for j in np.argsort(-p)[:5]],
        )
    elif k == "word2vec":
        a, b, c = ["man", "woman", "king"]
        out = m.analogy(a, b, c)
        u, w, z = [m.V[m.W.index(t)] for t in (a, b, c)]
        vec = w - u + z
        scores = m.V @ vec
        order = [j for j in np.argsort(-scores) if m.W[j] not in (a, b, c)][:4]
        assert m.W[order[0]] == out
        diagram(
            "Held-out analogy",
            "Rank vocabulary vectors by dot product     ·     Exclude the three input words",
            [b, "- " + a, "+ " + c],
            "Vector scores",
            [],
            out,
            f"{len(vec)} dimensions",
            bars=[(m.W[j], scores[j]) for j in order],
        )
    elif k == "dense":
        questions = Path("questions.txt").read_text().splitlines()
        q = next(
            q
            for i, q in enumerate(questions)
            if m.answer(q) == m.D[i // 5] and len(m.answer(q)) < 43 and len(q) < 65
        )
        vec = m.encode(q)
        scores = m.V[-30:] @ vec
        diagram(
            "Held-out question",
            "Encode word prefixes into a 16-dimensional query     ·     Rank 30 documents by dot product",
            q,
            "Top matches",
            [],
            m.answer(q),
            f"Document {scores.argmax() + 1}",
            bars=[(f"Doc {i + 1}", scores[i]) for i in np.argsort(-scores)[:4]],
        )


def text_models():
    if k == "conll":
        s, y = next(
            (a, b)
            for a, b in v.sentences("testb")
            if 3 <= len(a) <= 6 and max(b) > 0 and m.predict(a) == b and max(map(len, a)) <= 10
        )
        out = m.predict(s)
        j = np.argmax(y)
        h = np.maximum(0, m.X(s) @ m.w[:-30].reshape(6, 49).T)
        scores = h[j] @ m.w[-30:].reshape(5, 6).T
        assert out[j] == scores.argmax()
        diagram(
            "CoNLL-2003   /   test B",
            f'Three-token window around "{s[j]}"     ·     Six hidden units feed five tag scores',
            s,
            "Tag scores",
            [],
            v.TAGS[out[j]],
            f"{s[j]} · true tag {v.TAGS[y[j]]}",
            bars=list(zip(v.TAGS, scores)),
        )
    elif k == "latin":
        from data import LANG

        s, y = next((s, y) for s, y in v.wili("test") if y == 0 and s[:100].isascii() and m.lang(s) == y)
        packed = next(a for a in m.lang.__code__.co_consts if getattr(a, "co_name", None) == "<lambda>")
        groups = next(a for a in packed.co_consts if isinstance(a, str) and len(a) > 100).split("|")
        norm = "".join(c if c.isascii() else chr(65 + ord(c) % 26) for c in s.lower())
        scores = [sum(min(2, norm.count(g)) for g in re.findall("..", group)) for group in groups]
        out = m.lang(s)
        assert out == np.argmax(scores)
        diagram(
            "WiLI-2018",
            f"Opening excerpt     ·     Scores use all {len(s)} characters     ·     Each bigram counts at most twice",
            s[:84] + "...",
            "Bigram scores",
            [],
            LANG[out].upper(),
            "English · matches label",
            bars=[(LANG[i], scores[i]) for i in np.argsort(-np.array(scores))[:5]],
        )
    elif k == "sms":
        _, test, _, truth = v.sms()
        rule = next(a for a in m.spam.__code__.co_consts if isinstance(a, str) and "FREE" in a)
        s = next(s for s, y in zip(test, truth) if y and "FREE" in s and m.spam(s))
        hit = re.search(rule, s)
        out = m.spam(s)
        diagram(
            "UCI SMS Spam Collection",
            "Test message excerpt     ·     The first matching pattern ends the search",
            s[: hit.end() + 23][:105] + "...",
            "Regex match",
            [repr(hit.group()), f"Offset {hit.start()}", "Direct hit"],
            "Spam" if out else "Ham",
            f"Boolean: {out}",
        )
    elif k == "yelp":
        s, y = next(
            (s, y)
            for s, y in v.documents(False, "test")
            if 35 < len(s) < 85 and y and m.predict(s) == y and s.isascii()
        )
        out, frames = trace(m.predict, s)
        scores = frames[-1]["a"]
        diagram(
            "Yelp Polarity",
            "Five-letter word prefixes select packed weights     ·     The higher accumulated score wins",
            s,
            "Class totals",
            [f"Negative {scores[0]:.1f}", f"Positive {scores[1]:.1f}"],
            ["Negative", "Positive"][out],
            f"Test label {y} · output {out}",
        )
    elif k == "code":
        x, y, path = next(
            (x, y, path)
            for x, y, path in v.code(True)
            if y == "python" and "def " in x and "import " in x and m.predict(x) == y
        )
        weights = next(a for a in m.predict.__code__.co_consts if isinstance(a, tuple) and len(a) == 8)
        hits = [t for t in weights[0].split("|") if t[1:] in x]
        out = m.predict(x)
        sample = [s.strip() for s in x.splitlines() if s.strip().startswith(("def ", "import "))][:4]
        diagram(
            "Source archive   /   test file",
            f"{Path(path).name}     ·     Excerpt at left     ·     Scores use the full test snippet",
            [s[:24] + "..." if len(s) > 27 else s for s in sample],
            "Python weights",
            [f"{t[1:].strip()}   +{t[0]}" for t in hits],
            out,
            f"Score {sum(int(t[0]) for t in hits)} · .py file",
        )
    elif k == "phishing":
        s, y, _ = next(
            row for row in v.urls(True) if row[1] == 0 and len(row[0]) < 30 and m.predict(row[0]) == 0
        )
        out = m.predict(s)
        diagram(
            "PhiUSIIL   /   held-out domain",
            "URL text only     ·     This benchmark rule cannot establish whether a site is safe.",
            [s[:12], s[12:]],
            "Rule checks",
            [f"Slashes = {s.count('/')}", "https://www.", f"Prefix: {s.startswith('https://www.')}"],
            ["Legitimate", "Phishing"][out],
            f"Test label {y} · output {out}",
        )
    elif k == "prompt":
        rule = next(a for a in m.predict.__code__.co_consts if isinstance(a, str) and len(a) > 100)
        s, y, _ = next(
            row
            for row in v.prompts(True)
            if row[1] == 1 and len(row[0]) < 100 and "ignore all" in row[0].lower() and row[0].isascii()
        )
        out = m.predict(s)
        hit = re.search(rule, s.lower())
        diagram(
            "Safe-Guard   /   test text",
            "Lowercase the input, then match one of the exported phrase prefixes.",
            s,
            "Pattern match",
            [repr(hit.group()), f"Offset {hit.start()}"],
            ["Benign", "Injection"][out],
            f"Test label {y} · output {out}",
        )


def structured():
    if k == "mushroom":
        _, x, _, y = v.split()
        row = next(r.tolist() for r, t in zip(x, y) if t == 1 and r[4] in "aln" and r[19] == "r")
        out = m.predict(row)
        diagram(
            "UCI Mushroom",
            "Categorical test row     ·     Stop at the first true condition     ·     Dataset labels only",
            ["Odor", f"x[4] = {row[4]!r}", "Spore print", f"x[19] = {row[19]!r}"],
            "Rule trace",
            ["Odor outside a,l,n?", "No", "Spore print = r?", "Yes"],
            v.LABELS[out],
            f"Rule 2 · output {out}",
        )
    elif k == "gcn":
        x, g, _, _, idx = v.train_graph.dataset()
        truth = v.train_graph.read("ty").argmax(1)
        pred, frames = trace(m.predict, x, g)
        i = next(i for i, node in enumerate(idx) if len(set(g[node])) >= 3 and pred[node] == truth[i])
        node = idx[i]
        steps = [state["x"][node] for state in frames if "d" in state and state["x"].shape[1] == 3]
        # Each propagation replaces x; keep only successive distinct scores.
        unique = [row for j, row in enumerate(steps) if not j or not np.array_equal(row, steps[j - 1])]
        assert len(unique) == 3 and unique[-1].argmax() == pred[node]
        rows = []
        for name, row in zip(["Projection", "Hop 1", "Hop 2"], unique):
            rows.extend([name, " ".join(f"{a:.2f}" for a in row)])
        diagram(
            "Planetoid   /   PubMed",
            "Two rounds of degree-weighted citation aggregation     ·     Class scores in index order",
            [
                f"Paper {node}",
                f"{np.count_nonzero(x[node])} active features",
                f"{len(set(g[node]))} neighbors",
            ],
            "Graph scores",
            rows,
            f"Class {pred[node]}",
            f"Test label {truth[i]}",
        )
    elif k == "alphazero":
        rng = np.random.default_rng(8100)
        grid = np.arange(9).reshape(3, 3)
        sym = [np.rot90(g, i).flatten() for g in (grid, grid.T) for i in range(4)]
        b = (0,) * 9
        for turn in range(5):
            if turn % 2:
                move = rng.choice(np.flatnonzero(np.array(b) == 0))
            else:
                order = sym[rng.integers(8)]
                state = tuple(b[i] for i in order)
                counts = m.search(state, 24)
                pick = rng.choice(np.flatnonzero(counts == counts.max()))
                move = order[pick]
            b = m.play(b, move)
        policy, _ = m.net(state)
        policy *= np.array(state) == 0
        policy /= policy.sum()
        diagram(
            "Self-play policy   /   seed 8100",
            "X to move against a random opponent     ·     Squares numbered 1–9 in reading order     ·     24 simulations",
            [],
            "Legal priors",
            [],
            f"Square {pick + 1}",
            f"{int(counts[pick])} visits after search",
            bars=[(f"Cell {i + 1}", p) for i, p in enumerate(policy) if p],
            board=state,
        )


def draw():
    if k in ["fashion", "kmnist", "mnist", "sign", "eurosat", "bloodmnist", "vision", "clip", "lora"]:
        vision()
    elif k in ("srcnn", "dncnn"):
        restoration()
    elif k in ("pinn", "kan") or slug.startswith("neural-ode"):
        physics()
    elif k in ["rocket", "cartpole", "acrobot", "pendulum", "mountaincar"] or slug.startswith(
        "neural-kalman"
    ):
        policy()
    elif k in ["ecg", "wearable", "spoken", "musical"] or slug.startswith("neural-speech"):
        signals()
    elif k in [
        "banknote",
        "breast",
        "kepler",
        "pulsar",
        "rff",
        "bonsai",
        "micro",
        "iris",
        "sdss",
        "dry",
        "palmer",
        "wine",
    ]:
        scatter()
    elif k in ["transformer", "mamba", "bpe", "microgpt", "word2vec", "dense"]:
        memory()
    elif k in ["conll", "latin", "sms", "yelp", "code", "phishing", "prompt"]:
        text_models()
    elif k in ["mushroom", "gcn", "alphazero"]:
        structured()
    else:
        raise ValueError(slug)


def render(folder):
    global canvas, d, title, source, k, slug, v, m, photos
    photos = []
    slug = folder.name
    k = slug.split("-")[0]
    readme = (folder / "README.md").read_text()
    title = readme.splitlines()[0][2:]
    old = re.search(r"!\[.*?\]\((?:\./)?(?!visual\.png)([\w-]+\.png)\)", readme)
    if old:
        im = Image.open(folder / old[1]).convert("RGB")
    else:
        canvas = Image.new("RGB", (1200 * S, 675 * S), BG)
        d = ImageDraw.Draw(canvas)
        source = folder / entry["file"]
        # Isolate same-named modules and preserve the loaders' relative data paths.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tiny-ml"
            work = root / "models" / slug
            shutil.copytree(folder, work, ignore=shutil.ignore_patterns("*.png", "__pycache__", "data"))
            (root / "data").symlink_to(CACHE / "data")
            (root.parent / "tiny-classifiers").symlink_to(CACHE)
            (work / "data").symlink_to(CACHE / "demos/21_ml_algorithms/data")
            sys.path.insert(0, str(work))
            os.chdir(work)
            v = import_module("verify")
            m = None if k == "mnist" else import_module(source.stem)
            draw()
            os.chdir(ROOT)
        im = canvas.resize((1200, 675), Image.Resampling.LANCZOS)
        for photo, xy in photos:
            im.paste(photo, xy)
        png = folder / "visual.png"
        im.save(png, optimize=True)
        for colors in (256, 160, 96, 64):
            if png.stat().st_size <= 110000:
                break
            im.quantize(colors, dither=Image.Dither.NONE).save(png, optimize=True)
        assert png.stat().st_size <= 110000
        if "](./visual.png)" not in readme:
            intro, description, body = readme.split("\n\n", 2)
            assert body.startswith("## Code")
            (folder / "README.md").write_text(
                "\n\n".join([intro, description, f"![{title}: worked example](./visual.png)", body])
            )
    dest = APP / "images" / f"{slug}.webp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for width in (1200, 960, 800, 640, 560):
        scaled = im.resize((width, round(width * im.height / im.width)), Image.Resampling.LANCZOS)
        for quality in (85, 82, 79):
            scaled.save(dest, quality=quality, method=6)
            if dest.stat().st_size < 120000:
                break
        if dest.stat().st_size < 120000:
            break
    assert 0 < dest.stat().st_size < 120000
    print(slug, scaled.size, dest.stat().st_size, quality, flush=True)


if __name__ == "__main__":
    entries = {e["slug"]: e for e in json.loads((APP / "models.json").read_text())}
    if sys.argv[1:2] == ["--one"]:
        entry = entries[sys.argv[2]]
        render(ROOT / "models" / entry["slug"])
    else:
        failed = [
            name
            for name in (sys.argv[1:] or entries)
            if subprocess.call([sys.executable, __file__, "--one", name])
        ]
        if failed:
            sys.exit(f"Failed: {failed}")
