"""Score generated digits with an independent classifier."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix, pairwise_distances
from sklearn.svm import SVC

from data_split import split
import ddpm_tiny as ddpm

HERE = Path(__file__).resolve().parent


def preview(name, labels, rows):
    canvas = Image.new('RGB', (920, 76*len(rows)+20), '#11151d')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=19)
    for row, (label, images) in enumerate(zip(labels, rows, strict=True)):
        top = 16+76*row
        draw.text((20, top+21), label, fill='#dce6ef', font=font)
        for col, x in enumerate(images):
            im = Image.fromarray(np.rint(x.reshape(8,8)*255).astype('B'))
            canvas.paste(im.resize((64,64), Image.Resampling.NEAREST), (156+76*col,top))
    canvas.save(HERE / name)


def diffusion(x, test, y, labels):
    clf = SVC(C=10).fit(x,y)
    c = np.repeat(np.arange(10),50)
    samples = ddpm.generate(c,seed=910273)
    assert samples.shape == (500,64) and np.all((0<=samples)&(samples<=1))
    pred = clf.predict(samples)
    print(confusion_matrix(c, pred))
    correct = (pred==c).sum()
    print(f'Reference on real test: {clf.score(test,labels):.4%}')
    print(f'DDPM: {correct}/500 = {correct/500:.2%}')
    assert correct >= 450
    stats = []
    for digit in range(10):
        group = samples[c==digit]
        d = pairwise_distances(group)
        pairs = d[np.triu_indices(50,1)]
        np.fill_diagonal(d,np.inf)
        near_real = pairwise_distances(group,x).min(1)
        # Pool 2x2 blocks to check for shape variation beyond pixel noise.
        def pooled_var(a):
            return a.reshape(-1,4,2,4,2).mean((2,4)).var(0).mean()
        ratio = pooled_var(group)/pooled_var(x[y==digit])
        stats.append([group.var(0).mean(), pairs.mean(), d.min(1).mean(), near_real.mean(),ratio])
        assert pairs.min() > .1 and near_real.min() > .1
    print('Pixel variance, pair L2, generated NN L2, train NN L2, pooled variance / real')
    print('class means:', np.mean(stats,axis=0))
    print('class minima:', np.min(stats,axis=0))
    assert np.all(np.min(stats,axis=0) > [.01,1,.5,.5,.15])
    path = ddpm.generate(np.arange(10),seed=48367,trace=True)
    assert np.array_equal(path[-1],ddpm.generate(np.arange(10),seed=48367))
    times = [100,70,50,40,30,20,10,0]
    preview('ddpm_preview.png',[f't = {t}' for t in times]+['More samples']*2,
            [path[100-t] for t in times]+[samples[::50],samples[1::50]])


if __name__ == '__main__':
    for module, limit in [(ddpm,2500)]:
        path = Path(module.__file__)
        raw = path.read_bytes()
        print(path.name,len(raw),'bytes')
        assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    data = split()
    print('train', len(data[0]), 'test', len(data[1]))
    diffusion(*data)
