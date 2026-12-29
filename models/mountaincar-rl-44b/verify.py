from pathlib import Path
import gymnasium as gym
import numpy as np
import mountaincar_tiny
from control import returns


def size(module, limit):
    data = Path(module.__file__).read_bytes()
    assert all(b == 10 or 32 <= b <= 126 for b in data)
    assert len(data) < limit
    print(module.__name__, len(data), 'bytes')


if __name__ == '__main__':
    print('Gymnasium',gym.__version__,'NumPy',np.__version__)
    name,module,limit,n,target = ('MountainCarContinuous-v0',mountaincar_tiny,150,1000,93)
    size(module,limit)
    scores = returns(name,module.act,range(1000,1000+n))
    print(name,'seeds 1000..'+str(999+n),'mean',scores.mean(),'min',scores.min())
    for start in range(0, n, n//5):
        block = scores[start:start+n//5]
        print(start+1000, block.mean(), block.min(), block.max())
    assert scores.mean() >= target
