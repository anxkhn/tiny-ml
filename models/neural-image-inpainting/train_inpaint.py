"""Train a rotation-shared residual predictor on BSDS500 train only."""

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "sr_bench"
SOURCE = """import numpy as n,base64
def inpaint(img,mask):
 m=n.asarray(mask,bool);x=n.where(m,0,img).astype('f')
 for _ in range(64):
  a=n.pad(x,1,'edge');x[m]=((a[2:,1:-1]+a[:-2,1:-1]+a[1:-1,2:]+a[1:-1,:-2])/4)[m]
 def p(a,k):return n.lib.stride_tricks.sliding_window_view(n.pad(a,k//2,'edge'),(k,k))[m]
 w=n.frombuffer(base64.b85decode('BLOB'),'b').astype('f').reshape(-1,36)/64
 y=x[m];a=(p(x,5)-y[:,None,None])/16;b=p(m,3)
 for i in range(4):
  z=n.c_[a.reshape(len(y),25),b.reshape(len(y),9)]
  y+=4*((z@w[:,:34].T+w[:,34]).clip(0)@w[:,35]);a=n.rot90(a,1,(1,2));b=n.rot90(b,1,(1,2))
 x[m]=y.clip(0,255);return x
"""


def examples():
    rng = np.random.default_rng(314)
    index = json.loads((DATA / "bsds.json").read_text())["tree"]
    for item in index:
        path = DATA / "train" / Path(item["path"]).name
        if (
            "/images/train/" not in item["path"]
            or path.suffix != ".jpg"
            or not path.exists()
        ):
            continue
        raw = path.read_bytes()
        assert (
            hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() == item["sha"]
        )
        img = np.asarray(Image.open(path).convert("L"), dtype="f")
        for side in (1, 1, 1, 3):
            m = rng.random((img.shape[0] // side + 1, img.shape[1] // side + 1)) < 0.5
            m = m.repeat(side, 0).repeat(side, 1)[: img.shape[0], : img.shape[1]]
            x = np.where(m, 0, img)
            for _ in range(64):
                a = np.pad(x, 1, "edge")
                x = np.where(
                    m,
                    (a[2:, 1:-1] + a[:-2, 1:-1] + a[1:-1, 2:] + a[1:-1, :-2]) / 4,
                    img,
                )
            ids = tuple(rng.choice(np.argwhere(m), 3072).T)

            def patch(a, k, ids=ids):
                return np.lib.stride_tricks.sliding_window_view(
                    np.pad(a, k // 2, "edge"), (k, k)
                )[ids]

            a = (patch(x, 5) - x[ids][:, None, None]) / 16
            b = patch(m, 3)
            yield np.c_[a.reshape(-1, 25), b.reshape(-1, 9), (img[ids] - x[ids]) / 16]


def train():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    samples = torch.from_numpy(np.concatenate(list(examples())))
    print("training patches", len(samples))
    order = np.arange(25).reshape(5, 5)
    inner = np.arange(25, 34).reshape(3, 3)
    idx = torch.tensor(
        np.stack(
            [
                np.r_[np.rot90(order, i).ravel(), np.rot90(inner, i).ravel()]
                for i in range(4)
            ]
        )
    )
    w = torch.nn.Parameter(torch.randn(8, 36) * 0.14)
    opt = torch.optim.Adam([w], lr=0.008)
    for step in range(6500):
        batch = samples[torch.randint(len(samples), (1024,))]
        q = (
            w + ((w * 64).round().clamp(-127, 127) / 64 - w).detach()
            if step >= 4800
            else w
        )
        hidden = (batch[:, idx] @ q[:, :34].T + q[:, 34]).relu()
        error = (hidden @ q[:, 35]).mean(1) - batch[:, -1]
        loss = (error.square() + 0.08 * error.abs()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 4800:
            opt.param_groups[0]["lr"] = 0.001
    blob = base64.b85encode(
        (w.detach().numpy() * 64).round().clip(-127, 127).astype("i1").tobytes()
    ).decode()
    src = SOURCE.replace("BLOB", blob)
    print(len(src))
    assert len(src) < 1000
    (HERE / "inpaint_tiny.py").write_text(src, encoding="ascii")


if __name__ == "__main__":
    train()
