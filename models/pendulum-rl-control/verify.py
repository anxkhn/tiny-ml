from pathlib import Path
import numpy as np
import gymnasium as gym
from pendulum_tiny import act


def observe(t,v):
    return np.array([np.cos(t),np.sin(t),v],dtype=np.float32)


def step(t,v,u):
    # https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/classic_control/pendulum.py
    u = np.clip(u,-2.,2.)
    reward = -(((t+np.pi)%(2*np.pi)-np.pi)**2 + .1*v**2 + .001*u**2)
    v = np.clip(v+(15*np.sin(t)+3.*u)*.05,-8.,8.)
    return t+v*.05,v,reward


def pendulum():
    env = gym.make('Pendulum-v1')
    assert env.spec.max_episode_steps==200
    h = np.array([np.pi,1.])
    initial = np.array([np.random.default_rng(i).uniform(-h,h) for i in range(1000,2000)])
    returns = []
    for seed,(t,v) in enumerate(initial,1000):
        obs,_ = env.reset(seed=seed)
        assert np.array_equal(obs,observe(t,v))
        total = 0.
        for k in range(200):
            torque = np.array([act(obs)],dtype=np.float32)
            assert env.action_space.contains(torque)
            t,v,r = step(t,v,torque[0])
            obs,reward,done,truncated,_ = env.step(torque)
            assert not done and truncated==(k==199)
            assert np.array_equal(obs,observe(t,v)) and abs(r-reward)<1e-10
            total += reward
        returns.append(total)
    env.close()
    mean = np.mean(returns)
    print('Pendulum-v1, seeds 1000..1999, Gymnasium',gym.__version__,'mean',mean)
    rng = np.random.default_rng(42)
    scores = [np.array(returns)]
    for name in ['random','PD']:
        t,v = initial.T
        total = 0.
        for _ in range(200):
            x,y,w = observe(t,v)
            u = rng.uniform(-2,2,len(t)) if name=='random' else -16*y-4*w
            t,v,r = step(t,v,u)
            total += r
        print(name,total.mean())
        scores.append(total)
    angle = abs(initial[:, 0]) * 180 / np.pi
    print('Initial degrees, episodes, policy, random, PD')
    for lo, hi in [(0, 60), (60, 120), (120, 180), (0, 180)]:
        mask = (angle >= lo) & (angle < hi)
        print(f'{lo}-{hi}', mask.sum(), *(f'{s[mask].mean():.4f}' for s in scores))
    return mean>=-160


if __name__=='__main__':
    for name,limit in [('pendulum', 200)]:
        raw = Path(__file__).with_name(name+'_tiny.py').read_bytes()
        print(name,len(raw),'bytes',flush=True)
        assert len(raw)<limit and all(b==10 or 32<=b<=126 for b in raw)
    assert pendulum(),'benchmark target missed'
