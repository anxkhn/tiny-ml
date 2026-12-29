"""Batch RK4 policy search using Gymnasium Acrobot's book equations."""
from pathlib import Path
import gymnasium as gym
import numpy as np


def derivative(s, torque):
    a,b,u,v=s
    c,d=np.cos(b),np.sin(b)
    i,j=3.5+c,1.25+.5*c
    h=4.9*np.sin(a+b)
    f=h+14.7*np.sin(a)-.5*v*(v+2*u)*d
    y=(torque+j*f/i-.5*u*u*d-h)/(1.25-j*j/i)
    return np.array([u,v,-(j*y+f)/i,y])


def score(weights, starts):
    s=np.broadcast_to(starts[:,None,:],(4,len(weights),starts.shape[1])).copy()
    i,j,k,l,m,n,p,q=weights.T[:,:,None]
    alive=np.ones(s.shape[1:],bool)
    cost=np.zeros_like(alive,int)
    for _ in range(125):
        a,b,u,v=s
        x,y,z,w=np.cos(a),np.sin(a),np.cos(b),np.sin(b)
        t=np.where(y*(i+j*z)+w*(k+l*x)+u*(m+n*z)+v*(p+q*x)>0,1,-1)
        r=derivative(s,t)
        h=derivative(s+.1*r,t)
        g=derivative(s+.1*h,t)
        s+=(r+2*h+2*g+derivative(s+.2*g,t))/30
        s[2]=np.clip(s[2],-4*np.pi,4*np.pi)
        s[3]=np.clip(s[3],-9*np.pi,9*np.pi)
        alive &= np.cos(s[0])+np.cos(s[0]+s[1])>=-1
        cost+=alive
        s[:,~alive]=0
    return cost.mean(1)


def source(w):
    return ('def act(s):\n x,y,z,w,u,v=s\n return 2*int(y*(%d+%d*z)+w*(%d+%d*x)'
            '+u*(%d+%d*z)+v*(%d+%d*x)>0)\n'%tuple(w)).replace('+-','-')


if __name__=='__main__':
    env=gym.make('Acrobot-v1')
    starts=[]
    for seed in range(256):
        env.reset(seed=seed)
        starts.append(env.unwrapped.state.copy())
    starts=np.array(starts,dtype=float).T
    rng=np.random.default_rng(32)
    elite=np.zeros((24,8))
    elite[:,6]=100
    for epoch in range(36):
        children=elite[rng.integers(24,size=168)]+rng.normal(size=(168,8))*max(2,60*.89**epoch)
        weights=np.vstack((elite,children)).round().astype(int)
        loss=score(weights,starts[:,rng.choice(256,24,replace=False)])
        elite=weights[loss.argsort()[:24]]
        print(epoch,loss.min(),elite[0],flush=True)
    best=elite[score(elite,starts).argmin()]
    Path(__file__).with_name('acrobot_tiny.py').write_text(source(best))
