from numpy import *
import base64
def render(H,W):
 y,x=ogrid[:H,:W]
 z=124
 for a,b,r,s,h,k in frombuffer(base64.b85decode('5z1~_f@0(8FjN0Ud!E)Y+>BG`p-I%GjGVeQl4JkKy><O%5}ry~Z<<{ugi0T9OrwD^7i&Dfw=bo7v=d=-7ho;fj$$opuAzNg0JwzrW{hS><&0WWnMkxcz-Dii&=!t{af-1-K4brt6E7Q(UAZXD<7?z-SAuO{;F+c4hg_gjj*6%umABdKekh$z&ww~)p-WeFj7%Dv@8L+BQ(Y)SKx+2QjHEzmBAksgcd4dbiz5F#n{t!_iF*)XS*dtJxpI6{G?E*riC9H+bY%mCPc1;weE*exG^qZbbzzj{5PyA7jIkhVh(=<<Z(osKFmKZ4q79w67XgyUZ*6+GHHl$ff=qIih-C)Rcu?j>6HA3f<FDT;`((LayI_|NrpK2Ajz0Qlg0dqxE}uE+Gn4&ZU+AbWjdQgpjVWPWeIbQOePgrCUq;uUD~&(@YjQHibxOja&-IKy0Bj2MZKd?5T7sl)bZ{c~iGOZWFx13ufNQvVVU`qMp?9({nq~*6tC9d+(~yi+WT{Ycxgj2FKH9WOd6W?-!a&t_MQ(j`wo<{K!)Fd#@ai&}Bu)l4YcOZV|7ZC&aEGA$giIZLEmV;*h;1e(y=vNa3W?!hIBr}hDruyUUS4yWU2b1`;xK4^3MmSdU1j{5aasQWGkj-Tx>>n2adb9w_$yr8KUS$%p=*Oo%gV_&j&rl1XF=;@C}WpLI9evmQ$&buTI14HhI;'),'B').astype(float).reshape(-1,6):
  u=x/W*255-a+1j*(y/H*255-b)
  v=u*exp(.0123j*h)
  z=z+(k-128)*2*exp(-(v.real/1.024**r)**2-(v.imag/1.024**s)**2)
 return z.clip(0,255)
