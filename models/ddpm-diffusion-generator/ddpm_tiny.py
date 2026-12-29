import numpy as n,base64
w=n.unpackbits(n.frombuffer(base64.b85decode(b'2GRun1M1~=GF=MJi!pZO8<+=D1=|zh$zmf|2+k)VZNM#%3uF$j6^Mz@9B>5|B0;0bEuafP2HAy*#n2;g2NnV`tjH~x3f2a%6Nrgo8*m7f2N9ltJwOWP1OAaefM3`<<PP|Oen2Z&08W8hr8nhSc_`jM7mx(#0Wl8{1Ly+#08ao5VgPvnuh2dJ0O~-W5ci>7=q`8xegGGs1E~j60sR2KKrP4%VgmR8z91clJ1`#9gyjGm01Kc6patxV@AD5*4z>depb+Q)SO9qd_l!Ml6XF-Sgw9|EkOI&H=z(;MO{)cLLAS7)$O9<`WESiNc4QTD7a$(g1r{I^hymgOw1Ixq-E0$L7MX&UARSNz+(`pN8_ZAOH~3ALpbf+a*a2z)4-nnN-<Sqy4zig`preog*Z~HyB9IBQ6M9XzpjD(DNDI&bnSfq|Uq}yl9+L!)fC<<D%z*+x($G(-0OSC<0R2SiS)Y8}zK|9`1BeE|1LYH<g<~nT?C1T0tpFVW0b~Hw0P!g1Bbh$t+Y;Y^1<(Re0_+o@P4x7CY>S={A0P`r3lc`ACDYCOvp0A_w19H}EI>DWpV66!0q6iXAOX+<^Z@LD4|-0`6VL&8$XjSZFA!CvJ&+RYm#vlBA#Io_x<C&A-e6q_H)@ymC*c8a04m}DSpe=JUceUWPK^bTA#0#0s(=DQ%E(`s0@4KRfw2JnSYFJJgF!Rw8|eYi0q_9v09?=)?8V7Y^OOm)0%8O3fw2JS0AExN*D*A-3G)Xq1jGT50OUwtY)@uUYP1{j2O<Q-0hj>d06Iob*FkBN8}SQzM3)dlpckq)`hw5^asWC22HiyWVVIEOu>{xvbbxFC9DoLIL(<?#uopZN{DOIa9snG`2Ykh|vkJr!Xb*hL+7NUAEI=3J4Y~kUggx^&W=qHcFaTBn4(JY(6`i16P!m86l!IMBJxB&<4zneZsM}};dI7HxYsd@W0q6qH5bMM(m=j_SP61-52XhX>2G$X6q%D{aWCoT4oTNRF3e*;ohl-@#;1Bi%ZxNZyEvN?UR<9@1$$g;(<N#QJYycd94^|GB6P@HeasZlu0<#jxJ*fcCLDEyJ(Es}ptUwNc1z-aZ4?+%d1yrETu>~r?0no{GJ+lu~4wi+B<mtK!On?TU+sHkb'),'B')).reshape(-1,3)@[4,2,1]
m=n.pad(w.reshape(-1,6),((0,0),(1,1))).reshape(10,5,64)/3.5-1
B=n.linspace(.001,.16,100)
def generate(c,seed=None,trace=False):
 u=m[n.atleast_1d(c)]
 r=n.random.default_rng(seed).standard_normal
 x=r((len(u),64))
 h=[x]
 for b,a in zip(B[::-1],(1-B).cumprod()[::-1]):
  d=x[:,None]-a**.5*u
  v=1-.94*a
  l=-(d*d).sum(2)/(2*v)
  p=n.exp(l-l.max(1,keepdims=True))
  e=((p/p.sum(1,keepdims=True))[:,None]@d)[:,0]*(1-a)**.5/v
  x=(x-b*e/(1-a)**.5)/(1-b)**.5
  if b>B[0]:x+=r(x.shape)*b**.5
  if trace:h.append(x)
 return ((n.array(h) if trace else x)+1).clip(0,2)/2
