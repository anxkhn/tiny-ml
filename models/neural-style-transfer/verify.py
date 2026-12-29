import numpy as np
from data import HERE, SR
from PIL import Image
from style_transfer_tiny import transform

def grams(x):
    out = []
    for _ in range(3):
        g = x.mean(2)
        d = 3*np.stack((np.diff(g,axis=1,append=g[:,-1:]),np.diff(g,axis=0,append=g[-1:])),2)
        f = np.dstack((x,d.clip(min=0),(-d).clip(min=0))).reshape(-1,7)
        out.append(f.T@f/len(f))
        h,w = np.array(g.shape)//2
        x = x[:2*h,:2*w].reshape(h,2,w,2,3).mean((1,3))
    return np.stack(out)


def check_style():
    # Reconstruct the exact training reference before 8-bit PNG rounding.
    y,x = np.indices((192,192))
    tone = np.sin(.07*x+.9*np.sin(.06*y))+.5*np.cos(.11*y)
    paper = 1/(1+np.exp(-4*(tone+.52*np.sin(1.6*x+.9*y+np.sin(.16*y)))))
    goal = grams([.03,.16,.21]+paper[...,None]*[.96,.68,.36])
    rows = []
    panels = []
    for name,count in [('Set5',5),('Set14',14)]:
        paths = sorted((SR/name).rglob('*_HR.png'))
        assert len(paths)==count
        for path in paths:
            with Image.open(path) as im:
                a = np.asarray(im.convert('RGB'))
            b = transform(a)
            assert b.shape==a.shape and b.dtype==np.uint8
            before,after = [np.mean((grams(z/255)-goal)**2) for z in (a,b)]
            gray = [z@[.299,.587,.114] for z in (a,b)]
            corr = np.corrcoef(*(g.ravel() for g in gray))[0,1]
            h,w = np.array(a.shape[:2])//4
            pooled = [g[:4*h,:4*w].reshape(h,4,w,4).mean((1,3)).ravel() for g in gray]
            rows.append((before,after,corr,np.corrcoef(*pooled)[0,1]))
            print(name, path.name, *rows[-1])
            if path == paths[0]:
                panel = Image.fromarray(np.hstack((a,b)))
                panels.append(np.asarray(panel.resize((800,round(800*panel.height/panel.width)))))
        report(name,rows[-count:])
    report('Combined',rows)
    Image.fromarray(np.vstack(panels)).save(HERE/'style_preview.png')


def report(name,rows):
    before,after,corr,structure = np.array(rows).T
    print(f'{name} n={len(rows)} Gram MSE {before.mean():.8f} -> {after.mean():.8f}, '
          f'reduction {1-after.mean()/before.mean():.4%}, mean per-image reduction {(1-after/before).mean():.4%}, '
          f'mean luma Pearson r={corr.mean():.5f}, 4x4 pooled r={structure.mean():.5f}')


if __name__ == '__main__':
    raw = (HERE/'style_transfer_tiny.py').read_bytes()
    print(len(raw), 'bytes')
    assert len(raw) < 1500 and all(b==10 or 32<=b<=126 for b in raw)
    check_style()
