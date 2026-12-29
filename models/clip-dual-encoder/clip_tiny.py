import numpy as p,re,base64
n=int.from_bytes(base64.b85decode('Tx1bZRkbBGq|jpUECmSBtpu*#eCamUirgq<PnPY|VPWE9ND8m;b#d2ky7{%jhM%A+r6i~QBo?<&cCU$Vv=P7bMV8XUU}In{{0mG1L$U3OtxRqwZJ^cp3+4lVsNT_pNIv`xLLQzH%2UNX8Gemq*}qkyix7F{NTbPqWTn_PydLL&D!9ADs^@r(ca-|$NE4oNY6)#VY&iLflzwMcAQ&w;y~K9q={@PS`;uI)n*JTgO&0%N-k&%x>4Kq_@3n~Rb#g{5$>=cPiPxu$-$8cSvPX_hFz3C8x2tT<vv2HWgK)^>jam=~Y~3io?M->E4Vh6heO9-wvy=#Qsw%Yomm7ZFN$JkK;q0M(vq%H|j2uoPcU#WMxbad0QJqDrBgOn|A7$EahZVI2Re9D?-)i(k%=M&TjEFseuRJ>jR3r4?9{Ok~-njvPnzlENiK;b=RPdLGa_2>`M~Ei)`4p<pKYGWqTjf{IUmQ|oodx}TTA3vJ_PWi-G@%~cOsFxb;y!e<y;(-Ea!L-XKwhaKEs7I66RA@0Zf-}%dRl7o@bj0was?myRl*F%4FuAY5`j08M%}w%0%>_98LS&T-@V8Yy>&LxFZt&&bL^;J+80TF@s(L9n?<ttM7h8-_y&u?$72Ora09*cE9$*nOrvY&Dn}_5{mO=@@Dz~i;KoX@92qkkX(ufb!doc0!MkhyB&2|P%!e<RN1rtkk*ldYi{qWo9&;V+RN2eQRW<RLhP9q<0o$ySz{id8mF66@6PpTCZ1bBpU62n;@jA@|4=I@zI>3DWpL^fmIMXB0r`n&uJ>>;f0e(#`bm%>kh0!f;?($#{Y@MB?F`l^1MN%BL9gOW#bg`*d1fxd=ypf3vwMRGXhJG^15@lRB+}+Kgx|XUPORTZg%r0UYtST6*S*d(#IISYr_esZ`;k!?%AFzOELhJ5gnf2>g2^5TGBe~7}buFTXG7XfybHYRw(0mRXC5JuFNW1|+r>!{_Q@My4HDy6jnRk!PaizdYyZLp^4Km0PfJNB_1*niJQ3}{a#5T++8k^;W8aBLwKS&fa*tsUk|10^aS^x3U8`1D91;54}QRM;j&}6xS2L#YuOW4yW6=Dquo}|=f%Q)Oe1%0jt`i1`6#E4-I>GXQ|uao73U@m4pomC@D#ugPqH!JVhhxo3>_EVKq87Vse<brhUY2rQ^S1w{@IS&!v@tB0@eu$V7j%Am-R~-5K)ria`gDyDOzMp}TJ|Y}Qhh++ti9Wu<a*V_yFCG+sIW8>Eumyo`s;JV#QM-+v%<=NTt{A^DcSr8-0@XuqBH6%qz7`jLCKPzd=v9)T0#8lLx62~UjuS8L9I&p;t0dPUo3(eVqKi9A$Ng*0HLhO6#i%Oh3~#SB-58BU2rrH_L8RnyU$cZRkwYA8kW_GI1KwJQ;>XbF3Sj;07`Na0-x!%&BQhigg_!Svs;xZ{?<o^2d&`lfhmZkNTN+r9d~%sLz>gp!K=AvVVWy7iOEoyCsHByGrd$C(#+v`J+fW3h=l3clWh&`(cxq<(3tZbMS*o4ke!cc94I<y*RdR_YWEPvV*nS90xs_DM;QJ{;dvA3gSMguP8?FZ;4C5vw`hC}%QY*;S(gu7aG|!=b)vfyw$ckX_-4r*jK5P*~%WoiTtI<-$-9#Yb66{9Bq3!_@Ep(soBP^_AT`pvmlOKFM{3T)NpGipz+_J9>Si-qR4D3uwzi@ifBjwyCO!s=6kGMv*#PpvFfSjjDW<zYGr`{ccqL;(LN%ClEvpuX|99uE01HGL#*)Ri+K0UCy#jYN9=s^;p>o)zcI7GME%TD5Z9*^QI_)h+n*d$QE7+HqL>UqcR(FCcGmY@v#cgf$RH1O<S3_}aIKh4%-G~HD}DE%WDK0K!3fTC`oXB@}!8cZJ03C2SQi$xDA2QId{V^=J;P#v;bhM69sI{DP*KLAF#GK=BPN3ZIydi<?wICkSN3zdV#80opGuniS51Uj~DnmLdDK~X?Vex2-S=-bl4OK-XiwpO!LAvh%?0%wT_tqdEqKnYx){&3J#mee*G7MYRZ_V6@|Q^h0E8E$pG$PU4V{XH^u#9WRPHb|6np-3)ngU0'),'big')
def w(a,b):
 global n
 r=[]
 for _ in range(a*b):n,d=divmod(n,7);r.append(d-3)
 return p.reshape(r,(a,b))
A,B,C=w(144,26),w(26,12),w(50,12)
def u(x):
 y=p.linalg.norm(x,axis=-1,keepdims=True)
 return p.where(y,x/p.maximum(y,1e-20),p.eye(12)[0])
def encode_image(X):
 x=p.asarray(X,float)
 a=x.reshape(-1,28,28)[:,2:26,2:26].reshape(-1,12,2,12,2).sum((2,4)).reshape(-1,144)
 return u(p.maximum(a@A,0)@B).reshape(x.shape[:-2]+(12,))
def encode_text(text):
 t=[s[:3] for s in re.findall('[a-z]+',text.lower())]
 return u([t.count(i) for i in 'and ang arc bar bas bel ben cap cir clo cro cur des dia dou eig ell fiv fla fou hoo hor lin loo low nin one ova pai pos rin rou sev six sla squ sta ste str tai thr to top tri twi two upp upr ver zer'.split()]@C)
