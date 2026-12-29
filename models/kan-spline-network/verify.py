from pathlib import Path
import numpy as np
import kan_tiny as kan
import mlp_baseline as mlp
import poly_baseline as poly




def check(module,limit):
    path = Path(module.__file__)
    raw = path.read_bytes()
    assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    print(path.name,len(raw),'bytes')


def physics():
    assert len({Path(m.__file__).stat().st_size for m in (kan,mlp,poly)})==1
    x,y = np.random.default_rng(20261230).uniform(-1,1,(2,100000))
    target = (x+y)/(1+x*y)
    results = []
    for model in (kan,mlp,poly):
        check(model,600)
        pred = np.concatenate([model.predict(a,b) for a,b in zip(np.split(x,20),np.split(y,20))])
        r2 = 1-np.mean((pred-target)**2)/target.var()
        results.append(r2)
        print(f'R2 {r2:.10f} on {len(x)} unseen pairs')
    assert results[0]>max(.99,*results[1:])


if __name__ == '__main__':
    physics()
