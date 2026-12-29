from pathlib import Path
import gymnasium as gym
import numpy as np
import rocket_tiny
from control import landing


def size(module, limit):
    data = Path(module.__file__).read_bytes()
    assert all(b == 10 or 32 <= b <= 126 for b in data)
    assert len(data) < limit
    print(module.__name__, len(data), 'bytes')


if __name__ == '__main__':
    size(rocket_tiny,800)
    offset,speed,time = np.array([landing(rocket_tiny.act,i) for i in range(1000,2000)]).T
    landed = (offset<=.1)&(speed<=.5)
    print('Rocket seeds 1000..1999, landed',landed.sum(),'/ 1000, max offset (m)',offset.max(),
          'max speed (m/s)',speed.max(),'mean time (s)',time.mean())
    for start in range(0, 1000, 200):
        block = slice(start, start+200)
        print(start+1000, landed[block].sum(), offset[block].max(), speed[block].max(), time[block].mean())
    assert landed.mean() >= .99
