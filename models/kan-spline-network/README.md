# Spline network for velocity addition

Combines two relativistic velocities. The 596-byte model scored R² 0.9999971280.

![Spline network for velocity addition: worked example](./visual.png)

## Code

[kan_tiny.py](kan_tiny.py), 596 bytes.

```python
from numpy import *
import base64
w=frombuffer(base64.b85decode('M1abGb(#yNVzI)x#K6+V4$Q>R1=Z`=h}`Ml8RH%1|LDc*aPA24jq?Zgboko(IsKLY@BvE%tOgGWeGB#tdk_;7zZHWRXB%rCn<4xpm?(WLz%X+)xjME$!ACDpCR@sBynnoZM1Vwqh?VT5c(47p0>1~vNXq=qJ<}xD!P+9;QQ=nPIp_W9s_a4U#_>S(t@aZ6ar@2vCjf&2;{-?twFxc^wGK=X_!GVso*ASZ(;qY=(<Zqp_%5k4@;K%`<wbK&I9b|fhJL(%4vU0~nTz0yB#eNJ^^A#)Lyk9(T#(n1tCRed&zNAGub}g#My$!Rn7pjU1=4%o)$79f+XuWA{vu~Dj5>ToAWeZ(vs&0+6l8>FRceZCS8m5|?Qqm_hjJNni*w|2D0Faig>?3G'),'<i2')/30000
a,b,c=w.reshape(3,-1)
u=linspace(-1,1,len(a))
v=sin(u*pi/2)
def predict(x,y): return interp(interp(x,v,a)+interp(y,v,b),u,c)
```

## Source data

The benchmark uses Feynman I.16.6 with light speed set to one. [train_kan.py](train_kan.py) generates floating-point triples `(x, y, (x+y)/(1+x*y))` locally. There is no dataset download.

## Test data and split

All three fits use the same 65,536 uniform pairs from [-1, 1) with seed 20. There is no validation set. Seed 20261230 generates 100,000 new test pairs from the same distribution.

## Evaluation breakdown

| Model | Bytes | Test R² |
| --- | --- | --- |
| Splines | 596 | 0.9999971280 |
| ReLU network | 596 | 0.9978978562 |
| Chebyshev polynomial | 596 | 0.9999393583 |

## How it works

Two learned curves transform the input speeds. A third maps their sum back to a speed. Each curve needs only 52 knot values because straight lines fill the gaps. The inner curves put more knots near the speed limits, where small changes can matter most.

## Reproduce

Run these commands from this folder in a Python 3.11 virtual environment. Leave assertions enabled.

```sh
python -m pip install numpy==2.4.6
python verify.py
```

The verifier checks the saved export. [train_kan.py](train_kan.py) contains the training code.
