import numpy as n
def predict(x):
 w=n.frombuffer(b"PNUYQOWRNOQLNKcWKSFXSYTCWoFOGUJM9OTTQKT[MPMWMOQRQOEPSLQNLLURNPMPTIN~R+<^@\\G.}UkF _ H6UjdQK]P8RQRRNFQPRO\\KNOOWPOKVIKRUSONEiWtSUWX!?~8KJRTQTJUJMN h^b K:}|F'[CTIcOGD=KjQVPLHNDSPKRGBQRBF0aLKR rm[#Ws|~N(VcSDvLu<l\\VMOPMRTRPSNHPLSQSPTOOOPNWTLXPYKTVMdB`KeR98GK^CNDTTM-UNKTVM]MANNOOQFK7iLIe]B^qd!;6AjfgSP@+MP?QLH<=W<NGHK O_.V.OOO3#4 ISC\\M]S`JhY^Np&hPVGOJ2=DGTK QZdZ]G)epJ\\eT9FB@XeHPBP} H]`idbX5:2K]GT=PQ[ECG@aDVWBU\\D",'B').astype('f')-79
 a,b,c=n.split(w,[275,396])
 x=n.asarray(x,'f');h,l=x.shape
 y=n.empty((2*h,2*l),'f')
 p=n.lib.stride_tricks.sliding_window_view(n.pad(x,2,'symmetric'),(5,5))
 for i in range(2):
  for j in range(2):
   z=p[:,:,::1-2*i,::1-2*j].reshape(-1,25)-x.reshape(-1,1)
   for m in a,b:z=(z@m.reshape(-1,11)).clip(0)
   y[i::2,j::2]=x+(z@c).reshape(x.shape)/48**3
 return y.clip(0,255)
