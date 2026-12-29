import gymnasium as gym
import numpy as np


def returns(name, act, seeds):
    env = gym.make(name)
    scores = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total = 0.
        while True:
            action = act(obs)
            if name == 'MountainCarContinuous-v0':
                action = np.array([action], dtype=np.float32)
            assert env.action_space.contains(action)
            obs, reward, done, truncated, _ = env.step(action)
            total += reward
            if done or truncated:
                scores.append(total)
                break
    env.close()
    return np.array(scores)


def landing(act, seed):
    # Point mass, 10 Hz thrust commands, piecewise constant wind acceleration.
    rng = np.random.default_rng(seed)
    x,y,u,v = rng.uniform([-35,55,-5,-8],[35,90,5,0])
    for step in range(150):
        a,b = act((x,y,u,v,step))
        assert 0 <= b and a*a+b*b <= 22**2+1e-9
        a += rng.normal(0,.35)
        b -= 9.81
        dt = .1
        # Solve for first ground contact, including between control updates.
        disc = v*v-2*b*y
        if disc >= 0 and disc**.5 > v:
            dt = min(dt, 2*y/(disc**.5-v))
        x += dt*(u+.5*dt*a)
        y += dt*(v+.5*dt*b)
        u += dt*a
        v += dt*b
        if dt < .1 or y <= 1e-10:
            return abs(x), np.hypot(u,v), (step*.1+dt)
    return np.inf,np.inf,15.
