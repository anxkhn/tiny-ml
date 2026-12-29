import numpy as n,base64
def g(x):
 a=n.asarray(x).T
 return n.nan_to_num(n.log(n.maximum(abs(n.array([*a,a[11]/a[12],a[13]/a[14],a[8]/a[7],a[6]/a[8],a[1]/a[0]**(1/3)]).T),1e-6)),nan=-3,posinf=10)
def f(x):
 p=n.frombuffer(base64.b85decode('77jx7;14AhBJL*l@%r$!`v6l78v+Ff3jGHX2p$g)6BQU89ViqF5eqpM2o(qf1QZeu3<n|a69Ezx*#Ge1=k(Vi-Q*t?6Yk6k)BNJ$+y&XP0Qn3M784j0`3D{T3FGhy4gTZ?{`&L%1u6u-=J?70Ni*RS<^cc@1`zu4@8o9L1P9*q(H8kUwFM33{uvbW3<&%%HSz@Z9RB%1%RAxq>F@phD6YN?|NAW$8RX&$>jvp1_x<SM8u1YS;r817CJ^Qo4#oZl2gRtb3LO{b9O&~F?f}H|1LNM*5e}%iCIb!n85{ix_5b<{<P_!w<n#C5*y;5I?Ed)V-3s*%_Wu0$-tYhk?Cb9C0^kI(7bN@$@emXG6G0~F{P^(!*bV~>BkSnP@(=?v790f-_0SRz)EGJR;v(!OCIsx=^7RqY45Rw)H1gTO?fMDV@!JI4'),'i1')
 m,s=p[:54].reshape(2,-1)/10
 w=p[54:].reshape(10,-1)/30
 return n.tanh((g(x)-m)/s@w[:,:-2].T+w[:,-2])@w[:,-1]+-53/30
