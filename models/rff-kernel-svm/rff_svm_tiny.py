import numpy as n,base64 as b
r=n.random.default_rng(42)
w=r.normal(size=(16,416))/105
h=r.uniform(0,2*n.pi,416)
a=n.unpackbits(n.frombuffer(b.b85decode('m`@aF-iPHg73TOdQ}SaolzDMp>I=pt#WInm4k_3%sgC&uoYZDsF<5kXQ*x??dhr$O1C;8uW%-FsCyngLeh-gWZR~KuG2bPl_O^9B1mUZpGRb7<ZaOt-r=ll68b`3D_(bXUI?E!WdMy_fbA~&(iIY3ho?zo)h&@fm<Hm;#Gw{*R96)(Yru?)<IdL-B=&>@b%VjE$iz%#sR(4-ZX+|94J}Ecdhob51X;4NN8BDloshTgAUKe<>ib#2LBb_N*b8zaeE1e+gQ70K2!ENc5i^r2E@Dwm#)EA?#q2+^(4K1W3S?msW<(^EPg{F%dRXb7fyByqM1KCn)d7-pdIl-)6>W;H9rEWit-&3&hs~U+$Im(Rdu@^7n$qdrnUf5xkeRM@h#XD58T~m20nH|~@oO90_QKfkAsJCUcWyn5SOJ7FDZEaY0XEkb}<)Y$J+Ec{rs&8VkykdN9kKyUm(H#B<vWQQ7SNDqel}|(3k;8EL6Wm8I?{d5|gk5k3&t4VfcVOi#-IDXnqCMb|JD_>uQ2O!Fe<4$(i=<(p>~>M&G|nH4iqv7*TU&$~#+dX{nfX2#WlcIKR6B6xHS?ZGA5NSTmZ@z6ns{Sj*@l=#rkrZwVz8mA<>-V-bj+NJoi?!DkDAEr%qEN;8q6^tiwqk<>Y#kD'),'B')).reshape(-1,10)*2.-1
def predict(x):return(n.cos(x@w+h)@a).argmax(1)
