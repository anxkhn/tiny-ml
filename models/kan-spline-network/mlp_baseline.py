from numpy import *
import base64
w=frombuffer(base64.b85decode('4IUuh9U11*F#{A8=Q+du<|POK-zSG51RMO<1Mw>@%lZoQ3N`}p_R%TR`0?%*9R>I|IkDIc2?_z{@eb{}0~rk@{uka0Fy_A+0vz?gB@rPV*ZTYf9sdL?B<S}d_5}mzG6m-WB`o@?Jr3&r`!CuZ{P->G3j_VtNBQLV=_=9h@A&~e`zRL=$OPXmE&2!a|L?c#1QOIK=F8J0820=DD+b&9AOH@&JN)MY93L|f7a$u#4d)}*H{;*?<HFYShVkvzD;Cn}!t>?c?hx~~?+Nbj2o&cS+}P*m!sRUT`3WB#@YL1~+~hkr4kjcQ&h+gH(FFMk{SgxhB_Y<wBk>URED1Z+AQ=Vx0NTPM=;ymn|He0+3HHO;+!Oxs)ztL@;v3xe1^(AT(d+jG2`U!}OBvrR@!{*$BHQcH9|;Z!<lqrG=hN`m@7?U(H6Q2)7E5~I'),'b')/64
a,b,c,d=w.reshape(4,-1)
def predict(x,y):return maximum(0,outer(x,a)+outer(y,b)+c)@d
