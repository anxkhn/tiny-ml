from numpy import *
import base64
def render(H,W):
 y,x,_=ogrid[:H,:W,:1]
 w=frombuffer(base64.b85decode('{1f`~5BT~H@Av=?`0fS>{_*}3==>A!0`vXW5a0X^2>kyL_5TtI7y9}S5&h=}=lu8$>Gk*c>Ko_><_G%~`uhqS`SbAz_4)PE^YIfA_Z1fi>+|pA2?HqoE(i?|{`wmXCj|rl3H|5{8U^|C^a<ws^z82>@$?V*_!#>D`V<lh@&oqf5by&R0}?6j{|O59`V$EM+4J=S+x8^p<NW#L=E4d63HbaVH1_V|?FQHz2nGlF2om-91_}xD2?q!'),'b')/16
 a,b,d=w[:30].reshape(3,10)
 return (124+32*sin(sin((x/W-.5)*8*a+(y/H-.5)*8*b+d)@w[30:180].reshape(10,15))@w[180:]).clip(0,255)
