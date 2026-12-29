import numpy as np


def scenes(images, count, seed, test=False):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(images))
    y,x = np.indices((48,48))
    for i in range(count):
        k = int(rng.integers(2,4))
        # Independent ink hues with a minimum separation. Last stroke wins.
        hue = rng.random()+np.arange(k)/k+rng.uniform(-.04,.04,k)
        colors = .56+.4*np.cos(2*np.pi*(hue[:,None]+np.arange(3)/3))
        ids = order[3*i:3*i+k]
        while True:
            owner = np.full((48,48),-1)
            area = []
            for j,idx in enumerate(ids):
                r,c = rng.integers(0,21,2)
                mask = images[idx]>90
                area.append(mask.sum())
                owner[r:r+28,c:c+28][mask] = j
            masks = owner == np.arange(k)[:,None,None]
            # Reserve half the spatial grid exclusively for test prompts.
            valid = masks & ((y+x)%2 == int(test))
            if (masks.sum((1,2)) > .45*np.array(area)).all() and valid.any((1,2)).all():
                break
        clicks = [tuple(rng.choice(np.argwhere(m))) for m in valid]
        rgb = np.where((owner>=0)[...,None],colors[owner],.13)
        image = np.uint8(np.clip(rgb+rng.normal(0,.073,rgb.shape),0,1)*255)
        yield image,masks,clicks,sum(area)>(owner>=0).sum()
