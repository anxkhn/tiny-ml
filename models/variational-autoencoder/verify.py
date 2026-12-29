"""Check latent classification and reconstruction on held-out digits."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.svm import SVC

from data_split import split
import vae_tiny as vae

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


def variational(x, test, y, labels):
    train_mu,_ = vae.encode(x)
    mu,lv = vae.encode(test)
    assert mu.shape == lv.shape == (len(test),6) and np.isfinite(lv).all()
    pred = SVC(C=10).fit(train_mu,y).predict(mu)
    print(confusion_matrix(labels, pred))
    correct = (pred==labels).sum()
    print(f'VAE latent: {correct}/{len(test)} = {correct/len(test):.4%}')
    assert correct/len(test) > .92
    recon = vae.decode(mu)
    pca = PCA(mu.shape[1],svd_solver='full').fit(x)
    baseline = pca.inverse_transform(pca.transform(test)).clip(0,1)
    errors = []
    for name, images in [('VAE',recon),('PCA',baseline)]:
        mse = np.mean((images-test)**2)
        errors.append(mse)
        print(f'{name}: MSE {mse:.9f}, PSNR {-10*np.log10(mse):.6f} dB')
    assert errors[0]<errors[1]
    ids = [np.flatnonzero(labels==c)[0] for c in range(10)]
    rows = [test[ids],recon[ids]]
    names = ['Test','Decoded']
    for a,b in [(0,6),(3,8),(4,9)]:
        line = vae.decode(np.linspace(mu[ids[a]],mu[ids[b]],100))
        assert np.allclose(line[[0,-1]],recon[[ids[a],ids[b]]])
        assert np.linalg.norm(np.diff(line,axis=0),axis=1).max()<.2
        rows.append(line[::11])
        names.append(f'{a} to {b}')
    np.random.seed(68231)
    prior = vae.generate(20)
    assert np.isfinite(prior).all() and prior.var(0).mean()>.01
    preview('vae_preview.png',names+['Prior']*2,rows+[prior[:10],prior[10:]])


if __name__ == '__main__':
    for module, limit in [(vae,2000)]:
        path = Path(module.__file__)
        raw = path.read_bytes()
        print(path.name,len(raw),'bytes')
        assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    data = split()
    print('train', len(data[0]), 'test', len(data[1]))
    variational(*data)
