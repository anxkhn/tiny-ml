import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'=P2VzOWRo}yh{t?)u<ge|HL)6HBhzuH?-N}(aEg6<_E_Sn*FCN!Z{I4LpM3e`q)aq;h^hM@X<skG7d_MAD*HO_fXkM%3D3FtMBs@S-s#^T@VxPBqvb(?U^mixw?2r<;%g}I4t_yRqs~ItvBSe`C`iV-Tufg4W_F@54*SgGEoO46jMsPyOG|?t^OiI%O|67+Sy>5LF4+Vr@}!H#59ww4W3U}iXm3Os0dWI;PcPoLP5jA0o$eS>b}M3Geztx8AwvXtCr)(q5L2!)g`l7-{)h%Q3VgMrRzBc!UCbQ@t#ponI}%jqa#(s;oi>UQcBXR{KKEkz=-NmI`S~j^#0hv3AO}iElB{$3%_wLS;jv(&>RNK1<lS*G&4Vz!B8qJZ@iY;=d#GmM#4ZLy*DjDv^v4-NC}sY(<)&AW8SdfDX_OcH&qG68Va*Ku|GG)69e!o-?~>B@tHjFy;tMA7AD9R9@N#<u|a01OVPP9{QT;~%SpB&My5N)8PFBS3&OfYLfcmMu`)`z^<Uuitu7zePzc)X%grwn=F$mR`<jwZ!|+E$8eq7}Jm3MKC&xfB'),"b")*0.012
e,u,Q,K,V,O,H=w.reshape(7,8,8)
def f(x):
 k,v=n.array(x[:-1]).reshape(-1,2).T
 s=e[x[-1]]@Q@(e[k]@K).T/8**.5
 a=n.exp(s-s.max())
 return (a/a.sum()@(u[v]@V)@O@H).argmax()
