import numpy as n
w=n.array([(ord(c)-35)//d%4-1.5 for c in r"8LHLM8=;W&20#GI-S&94L=.?DD@%Y6@R]4A@S&11T6$_S&6#'03H#*#5W#W&$?Z;SN:%J-RLQJH4X9<;<B1=S*G]X&#Wa*CPD)\Q43W)3&?,N:57;<@D5%7@-8S_.`>a'_;&L(R<0#9M0<U$SbR6J+3@^*(8*#2/$7T&'#C:'O>#CH-$RNH_X6$L=_>[GBA@]:<$.#N[1KS&T6?:7@T3';I==I=IQ4S&b33Q7_bMO'5,)KZRD=a.MB3I7aH`CL'E2b2C9<H9HM=*'4-53HUD2+-5A<#&B`3`*ODR*'2@BMa1,4A^=A<&GF_:)(S$7_$)0;T76C9#.`-#aM7T+`D6\@K(Q&3bZH>$'<X`3`S48@2#-??_-#$G3ZD)?`#NPP._G33(M-27#IT`T:;EX<1J2_?^J5\&9)ZE#7#DTR3#3&#" for d in(1,4,16)])[:-1].reshape(64,20)
b=n.array([ord(c)-65 for c in 'MEB,Q]OTWlZamUnP;a>[QCZB0K1Sihl`]UZRdOhD']).reshape(20,2)/3
def project(x):
 h=n.exp(x@w*(1.2/16))
 return h@b/h.sum(1,keepdims=True)
