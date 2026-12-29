import numpy as n,base64
w=n.frombuffer(base64.b85decode(b'2}NmteQHWIC>06_2nYuU2M7oW2?`1e3=Iws5D^j-6%`g178Vs05)cjx2?hiM0RRC1|Nj2|{r&y?{QLU)`S|zt_4M-b@bK^N@9*#L@bK~R^78ZZ^z`)f^z-uX?CIp++SJg^&Cb!)+TrQ(`ThX}1_uWS2nYxW2nPlO{qg4E-rnNs?d|IiO=LqW4fyl&>hAUO@$v8P?(FUC?Ca|4>FDU@=H=t!;o#rj-`?Hc-rwNj<mTw=?C$XK^7Qrh`1<?%{Qds_009F60|W#F1Ox;G0|NpA0s;a80s{jA0|Np90R8#%@a^Z~-{0lz^!^JPBr7j5Fe@Y*6cG>*5fT#<6B7{&|MBnp5hgoPQbsy!kE7)kJ4h`J2lU$6+S=ON+S=OO-{9fn<mc$=?C<jQ_xSw%{{R320s;X5{`>g$_4V}g^YZfY^7Hfa^Y!!d^Yrxe^z`%d^!4`m_xSnx`~3d@|NjF82M7rZ4G<F+85<lO85I!<1_1W$>+J9G_x=eMASWp-EiN%MHa9suKtn(>8xaQm{}2@l'),'b').reshape(3,140)/338
def score(x):
 z=n.clip(w@x,[-11.51, -3.94, -3.42],[-8.97, 4.42, 2.21])
 return ((x-z@w)**2).sum()
def predict(x):return score(x)>45.63592
