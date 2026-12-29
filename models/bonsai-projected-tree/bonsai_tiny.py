import numpy as n
p=n.array([(ord(c)-35)//d%9-4 for c in r"XKM0[2\QNceUCX8IHW98c]ZS:^n/BB]mKXMZ8U2._-fV1JAi[^TWTWN.e?J][]jCj8S^RYeZBiA^C[QHK@KJQLSphd/@1[I?2VQT]JM]$MBD9SApLTB^68Q9SCAJ9^J_dHEAZU_IKPK<VYfB;8]JKf?UJDA%BaA3UM;UU%TegT&Ig,C@]K]R^;7UWfLhJLZ:KKO7@BLZQZBg_XRd(-B90AM/CHB\U0^BK8ffNM75LR`JJ1ENLI?A)8MC9`&U%MIBo\&0ULlJ1T/Ia:^9I7:I/h@[\^/?EO8G@BP@VI/>TWYSLDDRUPK^@^>iUIo?GoU[STURVP?71BoA(9'1CKSHnHrJ^T'" for d in(1,9)])[:-1].reshape(77,9)
def predict(x):
 z=(x/50-1)@p[:16]/4
 w,v=(p[17:]@z.T).reshape(3,2,10,-1).swapaxes(0,1)
 a,b,c=w*n.tanh(v/3)
 return(a+n.where(z@p[16]>0,c,b)).argmax(0)
