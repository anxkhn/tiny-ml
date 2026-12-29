# Self-play tic-tac-toe

Guides Monte Carlo tree search in tic-tac-toe. The model uses 1665 bytes. Playing first against random moves, it won 253 games, drew 3 and lost none.

![Self-play tic-tac-toe: worked example](./visual.png)

## Code

[alphazero_tiny.py](alphazero_tiny.py), 1665 bytes.

```python
from numpy import *
import base64
w=frombuffer(base64.b85decode('50e{3_rN5wWBv3P2%{A%wfZJvZYJmk2;B4BAx-G}{|SB-{TuD}PaOW|Gt~=w=KLT$+;!<88|>(c7e(fA`uwOCfHLb98|3!k`v35Ie0$>pA-VVPaQPeh1>^}6<yAl*?j%g_@|fN8`yVGH`4bLv2X6mp^bF4Ga_d<30DwIf1{vuC^zxAr{NH~tNb)d1Df<XHt^Ld7t(^lN_MZtV5ijyTYZ=n`00e#r{Si$7I}q+&e|+u}{Ll{B#xmzRJ*xI|1o%`AI{5g))_}Ks02}rQ0afwF@yGtdJnt5L_C8O40SEgFjM&^I4j}OC=m@*;^Z9w{{MsPt@#^Wsn<4>!{vUqJBjWB290x4+5$B^+5A9d_E8AAZ<~H!@B?dWDeSioP>uC`DKm8`u`w0^j+Uq2O%E>YC@m&8P1r4_4NeV0a_J`&f0@@$_ejOL%^nd=_@&hCE<P1yZ1RN*dY#Q{=3aBYb(dP#or8S`@?te4f_16mrf93=9>$WKf>HrB7()=PCIE(`)`!EHhOvX69Paxq378MruS075gH+(`K1=+6+H`_rDHLol)Ck!DZ68a(|Fzy8+4JR%-6$%nyO#s}07W`*BI3tz>A^w>EMqq$k#V7h#vF}KPI*xvVAjKql6E+17T!7e3(D+-Ve}FHfN#lt;-Dh45jMD?PO93hV0)jtYfi2Jfgj3joG7Cs3+4>?ADu2R&MH@K)`hgonM<!^}#r%QpY4Z~D(-qzA|Jmgb_Yr=W!Tnd?on_kLK;`-byw*m`cgrrs#R;1Qg7`xgwBmmQf8g+ry*EXn7y|7h1L_IxfPaMh(7#!j4O;8)P7}js=s1EYCjN#M!h%jlCNC)*Gy6}GGRx}%RiIMoP~PbEAAvOUS`X`i8T*y~p?^jR'),'b')/64
def net(b):
 x=array(b)
 z=maximum(0,r_[x==1,x==-1,1]@w[:456].reshape(19,24))@w[456:].reshape(24,10)
 return exp(z[:9]),tanh(z[9])
def end(b):
 return anywin(b) or 0 not in b
def anywin(b):
 return -3 in [b[i]+b[i+j]+b[i+2*j] for i,j in ((0,1),(3,1),(6,1),(0,3),(1,3),(2,3),(0,4),(2,2))]
def play(b,i):return tuple(-x-int(j==i) for j,x in enumerate(b))
def search(b,n=24,f=net):
 d={}
 def go(b):
  if anywin(b):return -1
  if 0 not in b:return 0
  if b not in d:
   p,v=f(b)
   p=p*(array(b)==0)
   d[b]=p/p.sum(),zeros(9),zeros(9)
   return v
  p,c,s=d[b]
  i=where(p,s/maximum(1,c)+2*p*sqrt(1+c.sum())/(1+c),-inf).argmax()
  v=-go(play(b,i))
  c[i]+=1
  s[i]+=v
  return v
 for _ in range(n+1):go(b)
 return d[b][1]
```

## Source data

[train_az.py](train_az.py) generates games locally using the [AlphaZero self-play method](https://arxiv.org/abs/1712.01815). Each record stores nine signed cells, move probabilities and a game result. No download is needed.

## Test data and split

Training plays 40 rounds of 60 games each (2,400 games), with 36 simulations per move. There is no validation set. Evaluation plays 1,024 new games with seed 8100, 256 per seat and opponent. Positions can recur. The test measures play against these opponents, with random board orientations and tie breaks.

## Evaluation breakdown

| Opponent | Seat | Wins | Draws | Losses | Non-loss |
| --- | --- | --- | --- | --- | --- |
| random | first | 253 | 3 | 0 | 100.0000% |
| random | second | 218 | 37 | 1 | 99.6094% |
| uniform | first | 207 | 49 | 0 | 100.0000% |
| uniform | second | 81 | 151 | 24 | 90.6250% |

## How it works

A 24-unit hidden layer predicts move weights and a board value from the current player's perspective. Search uses those predictions to spend more visits on promising moves. The network stores signed byte weights. Both search players get 24 simulations per move. The uniform control assigns equal move weights and a zero leaf value.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6
python verify.py
```

The verifier checks the saved export. [train_az.py](train_az.py) contains the training code.
