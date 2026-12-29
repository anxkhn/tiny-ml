import numpy as n,base64
def predict(x):
 b=base64.b85decode('f-fvIr7(Cl(=#MBsx&?~Fup#rQ$0Vbm@suX;3)#F$}GYx$Smb71}>m3!Yr*UPAf(%iL!68fjCPvVzhlRKcr)?+c4KHaxES%|1N4UP%xt}sV;jhU@e$03olPCMK8TAH9Ac-X0m)fBskGDnmHXZ<Twi|-Zv&U;5kb;+AwM`MK3=vJTOTxv@zx{W-ul&GcXS@g)WsZ`!M+~<U02~Y%G&L3_Bq_u{u9EAux+Ei9Ovlpf$iTh(5hIZ!Rt_c`v#znJ+mn5-+MQATT^IQZef=vM+2ge=g}Z)i{edj5sGYW;;hT(>nPzy*!jXDms=ql{vUO<T(pFG&>eLUpjp`hdQ=8>pEyUM>=ggwK|(TY&z*X(K;_XS~@#9m^uwRayZ8}8N6(_RyJb0g1~P(89n<!cs}l{`Z=63>OhY_%q&knb3JRfK)A6uZ$KA7y6bJ~XEK?k9TBu-w)vFGRjZ{(w$ij*FGY27tBi_8WOB7))>$s;wCQolC6db}wzd3`PNsIY<dQg3lC^7*Nh@F7t(r+}nmHn$w;PJXKT^9~idme`Rcp}7ZFUrOayaYE=w=ce&1yGWk;vqg*&A{@B~r;FmPM>qy4<eUI#)MY{;wnUXsI-&+H9(>pUUG>8zgm2G|pE4x+zqW$6L0`T6~Kg)u$x-#@JRSjI(OWl4~SVJ7#va+_~DDIw=!%xaG38Vy<^Hwn)uW&CJfrWp1}yamgfi^Sd_5WU^ADQn}@dMRaYr<TBYTXJ-6Lxh1yE9FuKgXix9WxvYuHzSbh<l2;wp*BbG7d_L*ztj=dIHB*X9^w!3;dOaj^xgD~_DuO8GK^o=NHlVIoF_POaMaML@7;4f;?0)>Sj^5gd2H^TldwHbwu|FesX=8TlWG=%TO}Q_%vRqZbC9=4sk-aODsr7DK96`4wjki&cM;xAWE|I{bnYk@(?JRCrC7-zKVkIuBI((h2D=jPCj&-hXHDsP8YjxRWdMb30RSKA|rcIlru{8qI?NwJc?Qd6NiP>hVI<2=@ovulrVkxzb#3R~C(}!x)uBzsZn&jQf8d=EgF42|F*qlyvWlFOp+DDdg#cjIy(v`&{1yw96H<fw3B8qCWYCmk1$x?DQ-1<l~Uew!%CgQWm=9$ZsNrc{PIbl&XA;!0Dmg5AAKc{Nw)5*-7ifea<M<Z_Cn|45~wYcMHC@k*7OwA-=QZ*x8=o3=Pp|TfS7DQui+L^XC+r_PJPE@K@NaT$e%C0-RQMnqqJi3;<P`OWAiBjrzN!&kkBT>myl~$B-v1_hv9bIXpZMUY7yDw}#m8T@6jU^eT%V%mGmTo=l$~$CgTI-!Tosvdmj#}+cSzCF?o3?pfV#dL?#|pj6+_py?jw2**6x)tETiUvFMIA2!)Z%)noR{lewxXixIaZO#io*k>vb$uGw(zyv-f{-yk*#E{2OO4ZT`tM?owl61IXy;3oR-}bdw1maXyk5U-L45{jI~rlvk8{TWUkipO{o&DNaLKzT#_{LjX&bex#p_tIboYriMH)X*DghmwT?$5x~F5AT`T@)tIar|j@cerCV8FAtckL#YbTs`>f}xDZH~thyJXposauju8DPIHcC?|EIi{7?+_P3Avvls(7bh;p<MkC4+Qw6DI^}!T+I8ltcElaA%Hr~~o?*jPyJ+)L*<>-*WsW3VGHF|jTP=;W8=6Zcx!V~r=`E5^6_p1Sdg$T0JnfZ2%dw|Zkv7}C#L_|?;=RWle>&_fz#EfGGyW-`RyO00TA+_s?R2+gnpv#c*jd@z-Eqkyk=0s~Od6UsBa%d0a`K$Mwya*OC6jArRyQ<>I^{-7oNUV+xezm&Nv5{4+=i#4CRF52)ZMl#Y>Ej>sz}+Y*<7nNB#}0oHB96tChbzqcXGglZdqfow<T%YWw&DM@l>NIrh}C!HLg94`N@-wsijXnB_<b~jTzTL+a6|Eq?uOB-nQcHy4#KQWjbk+s!3w*-sNeh+_L)>jpp8O)i1TD>xxUWd%GNwe_@3;oa$E^jk}bMGaqU<i=90*ZMkHPyYg|RUU>Hst4Z8)NV;7%>TWqaX~^WZHnN+k6K+WymUS*luH$Xi-mynJHO!mxPisx3vTw?Zo2Hac<m5_L+W')
 a=n.frombuffer(b,'<e',172).astype('f');w=(n.unpackbits(n.frombuffer(b,'B',offset=344)).reshape(-1,3)@[4, 2, 1]-4).astype('f')
 def f(x):
  i=j=0
  x=x.reshape(len(x),*x.shape[1:3],-1)
  for c,k,p in[(8,3,2),(10,3,2),(14,2,1),(16,2,1),(14,2,1),(24,1,1)]:
   l=j+x.shape[3]*k*k*c
   x=n.lib.stride_tricks.sliding_window_view(x,(k,k),(1,2))
   t=w[j:l].reshape(c,-1)
   x=(x.reshape(-1,t.shape[1])@t.T).reshape(*x.shape[:3],c)*a[i:i+c]+a[i+c:i+c*2]
   i+=2*c;j=l
   h=x.shape[1]//2
   if p>1:
    for d in(1,2):
     z=x.swapaxes(1,d);x=n.maximum(z[:,:2*h:2],z[:,1::2]).swapaxes(1,d)
   if j<len(w):x=x.clip(0)
  return x.mean((1,2))
 x=(x.astype("f")-128)/64
 y=(sum(f(n.roll(x,(i,j),(1,2)))for i,j in [(0,0),(0,1),(0,-1),(1,0),(-1,0)])).argmax(1)
 return y+(y>8)
