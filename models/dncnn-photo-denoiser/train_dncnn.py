"""Fit a residual noise correction with fresh AWGN at every training step."""
from train_srcnn import HERE, train

if __name__ == '__main__':
    code = '''import numpy as n
def f(x):
 w=(n.frombuffer(WEIGHTS,'B').astype('f')-79)/48
 a,b,c,d,e=n.split(w,[325,338,507,520])
 x=n.asarray(x,'f')
 p=n.lib.stride_tricks.sliding_window_view(n.pad(x,2,'symmetric'),(5,5))
 z=(p.reshape(-1,25)-x.reshape(-1,1))/25
 for m,t in (a,b),(c,d):z=(z@m.reshape(-1,13)+t).clip(0)
 return x+25*(z@e).reshape(x.shape)
def predict(x):return (f(3*f(x))/3).clip(0,255)
'''
    (HERE/'dncnn_tiny.py').write_text(code.replace('WEIGHTS', train(True)))
