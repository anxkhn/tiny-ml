import base64
n=int.from_bytes(base64.b85decode('iFJhN=>XwgcyC-UgAuQ+qdo>TQ_{<a3=mMLyZLd2yK*8|*)BI!fQ`YXnK{Cf2sCLS331Pv$PaNZJ)lkevYlQl>)yu;*K_;D9VyjRRdzl?7?%M@D=YMJ$X#)(omNnj;6He>!$WB<Fn&f}wa3sT85nFYc4^Y^KU%6I@o>~fP7zzo5Iz7Q<_{~w(coD|_>sgCIeIARj@cL}1w5*N43;4_lW@*+A<Jkdm<H@;s&<A7MBKfp7CS|T+KjMeAD2)&w2S)Fppm*>L}IT*`^#>}rH4Mxah+`CGRu0SJ05(>Ao|-TEma$gl-tIoy<zqcD=cU}c0qvj@)SY{-$|JhzG=jbb3XPhLC@F}pjB5R70=x;W6Re?+iW83dng{|k|GJ)ZYQin)P+}IPPKRzK_p-3OX=GNcuKV|y6-E{sa4H`l1tzL7WC6`^@{6g4iGJ?7dSXaoURbHd&fQ6>rn$kR}a*UI`bx}1AS;ofm9Pj0bZqBp8HX;lp_dsLnP=-u`qT@yzN-1At;$UIjb_Uls^jpmr-GKwkjQ3qtay}muRnpxtq$bw<<Ap^~>}xuavWjPXv9YnudhW<T#OA46nDr7kuIybO{CMNQ)q4'),'big')
D=[bytes([i]) for i in range(256)]
P=[]
for i in range(256,480):
 n,a=divmod(n,i);n,b=divmod(n,i)
 P.append(chr(a)+chr(b));D.append(D[a]+D[b])
def encode(text):
 s=text.encode().decode('latin1')
 for i,p in enumerate(P,256):s=s.replace(p,chr(i))
 return list(map(ord,s))
def decode(ids):return b''.join(map(D.__getitem__,ids)).decode()
