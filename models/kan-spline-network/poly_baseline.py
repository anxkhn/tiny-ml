from numpy import *
import base64
w=frombuffer(base64.b85decode('BmmZ2MF43JK>*JMH2};4D*$!@AONxe6#)NSum9T7t^dgHx&KZ0&i~x|-v6=v>i^*WM*xG-i2x7{fdJ_TYXEZuR{(wjKma@eD*%cQt^ZjKtp7Iqw*RL4$^RGq+5a>C=KmA_MF5BIg#ZHke*nV)Yyc$!Spbj$L;&CbE&%KWvi~Uvu>bA>x&QwD%KxDL*#GJN<^Nv)KL85&dH`<wb^y-)WdKnCRREs=K>&6DECA{PzyGrYy#G@I!vBK+&;Pam+W(0E=l`nzHvpXbYXIQ<X#jHmTL6atOaKZ1IRGaBCjgHD%>T0j$^W$h&Hu;%*Z(d6;Q#3V>;K;WEdYQ0SO5tARsh8QO8{g4J^;-BE&%-h9{|Dt-2Ywy+yD9i-~W>U<^Mnc?Eek`^Z)$+AOOGqKLGarJ^)7lHUN_UEC9~`Apr6J7XS'),'<i2')/32767
coeffs=w.reshape(13,13)
def predict(x,y): return polynomial.chebyshev.chebval2d(x,y,coeffs)
