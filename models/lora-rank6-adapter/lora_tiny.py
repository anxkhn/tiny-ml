import numpy as n
def apply_lora(base,x):
 b,a=(n.frombuffer(b'SPed<n`E5e@BG`g9;GBc^ii=e>]>`nE^6DeFh?MsAN2qXd2XKYZliS.vR=:J>c:MKpE_4VWk\\F/7b6@dmBmtd@8hn]h:F6<l+zKnG8_El^7Y.zfJpZg<I3Y=s07:0Md>Vtkmi8vY\\6^DlGI/','B').reshape(2,6,12)*1.-82)*0.0215637
 w=base+b.T@a
 return w@x@w.T
