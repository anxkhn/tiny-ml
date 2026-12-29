import numpy as np
from data import HERE, mnist
from PIL import Image, ImageDraw
from scenes import scenes
from sam_prompt_tiny import segment
def flood(mask, click):
    out = np.zeros_like(mask)
    pile = [click]
    while pile:
        y,x = pile.pop()
        if 0 <= y < len(mask) and 0 <= x < len(mask[0]) and mask[y,x] and not out[y,x]:
            out[y,x] = True
            pile.extend((y+i,x+j) for i in (-1,0,1) for j in (-1,0,1) if i or j)
    return out


def preview(image, masks, clicks):
    panels = [Image.fromarray(image).resize((288,288),Image.Resampling.NEAREST)]
    for mask,(y,x) in zip(masks,clicks):
        panel = Image.fromarray(np.where(mask[...,None],image,image//6)).resize((288,288),Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(panel)
        u,v = int(x*6+3),int(y*6+3)
        draw.ellipse((u-7,v-7,u+7,v+7),outline='black',width=4)
        draw.ellipse((u-6,v-6,u+6,v+6),outline='white',width=2)
        panels.append(panel)
    Image.fromarray(np.hstack([np.asarray(p) for p in panels])).save(HERE/'sam_preview.png')


def check_sam(images):
    scores = []
    counts = np.zeros((2, 2), dtype=int)
    overlaps = prompts = 0
    saved = False
    for image,masks,clicks,overlap in scenes(images,1000,99235,test=True):
        overlaps += overlap
        rows = []
        predictions = []
        for target,click in zip(masks,clicks):
            assert sum(click)%2 and target[click]
            prompts += 1
            p = segment(image,click)
            predictions.append(p)
            for i in range(2):
                for j in range(2):
                    counts[i,j] += ((target == i) & (p == j)).sum()
            other = masks.any(0) & ~target
            fg = image.mean(2)>85
            local = fg & (np.linalg.norm(np.indices(fg.shape)-np.array(click)[:,None,None],axis=0)<=15)
            color = np.linalg.norm(image.astype(float)-image[click],axis=2)<.42*255
            def dice(a):
                return 2*(a & target).sum()/(a.sum()+target.sum())
            rows.append([dice(p),(p & other).sum()/other.sum(),dice(flood(fg,click)),
                         dice(local),dice(flood(color,click)),dice(color)])
        scores.append(np.mean(rows,axis=0))
        if not saved and overlap and len(clicks)==3:
            preview(image,predictions,clicks)
            saved = True
    print(f'SAM: {len(scores)} scenes, {overlaps} overlapping, {prompts} prompts')
    print(counts.tolist())
    names = ['Dice','leakage','flood','local','RGB flood','global RGB threshold']
    for name,value in zip(names,np.mean(scores,axis=0)):
        print(f'{name}: {value:.5%}')


if __name__ == '__main__':
    raw = (HERE/'sam_prompt_tiny.py').read_bytes()
    print(len(raw), 'bytes')
    assert len(raw) < 1500 and all(b==10 or 32<=b<=126 for b in raw)
    check_sam(mnist('t10k')[0])
