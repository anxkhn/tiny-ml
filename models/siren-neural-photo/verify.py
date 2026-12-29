"""Run with NumPy, SciPy, pooch and Pillow installed. No training."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.datasets import ascent


from train_inr import scores

HERE = Path(__file__).resolve().parent


def load(name, limit, fn):
    data = (HERE / name).read_bytes()
    assert len(data) < limit and all(b == 10 or 32 <= b <= 126 for b in data)
    ns = {}
    exec(data, ns)
    print(name, len(data), "bytes")
    return ns[fn], len(data)


def label(im, pos, text, size=22):
    ImageDraw.Draw(im).text(
        pos, text, font=ImageFont.load_default(size=size), fill="#192936"
    )


def photo():
    render, size = load("inr_photo_tiny.py", 500, "render")
    ref = ascent()
    pred = render(512, 512)
    assert np.allclose(render(128, 128), pred[::4, ::4])
    assert np.allclose(render(2048, 2048)[::4, ::4], pred)
    assert render(64, 96).shape == (64, 96)
    for stride in (4, 2, 1):
        n = 512 // stride
        image = render(n, n)
        assert np.allclose(image, pred[::stride, ::stride])
        psnr, ssim = scores(ref[::stride, ::stride], image)
        print(f"{n} PSNR {psnr:.8f} SSIM {ssim:.8f}")
    print(f"{ref.nbytes / size:.8f}x raw, PSNR {psnr:.8f} dB, SSIM {ssim:.8f}")
    assert psnr > 17 and ssim > 0.5
    im = Image.new("RGB", (1084, 588), "white")
    for left, title, image in [
        (20, "Ascent, 262,144 bytes", ref),
        (552, f"Neural field, {size} bytes", pred),
    ]:
        label(im, (left, 15), title)
        im.paste(Image.fromarray(image.round().astype("uint8")), (left, 56))
    im.save(HERE / "inr_compare.png")


if __name__ == "__main__":
    photo()
