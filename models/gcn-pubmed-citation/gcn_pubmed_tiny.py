import numpy as n,base64
def predict(x,g):
 x=x**0.25;x=x/n.linalg.norm(x,axis=1)[:,None]
 w=n.frombuffer(base64.b85decode('_lstCcSFf{`k9P*hpU#jo@Hd1MW&dBr|PSQimRvjm6w=^h*sP}xOK{wXm?kKhlrYasdI#NoO+9P$!4mDh`XwniJ2+Ahj+P(iHEA1h<1i%nXH?Mi3c=hnz?s*iJ5eWcD$R5R*83+W_GxAh?iz&dWngxcvpA7c!zg)d5UIehj(U)W{PMqc4W(UXm_e+dWDCYcbJD)r<r(!j+sVyx|xcZhu)mYsi~R1num$mcZrFY=%;weiJ6Ls%!rv~QihqAhI^-GcvFaXc8Yq6ig#vZc8Q6Nc4vr|hj?XYtay2djEHKVnu)28oNAbgj(BAh%XXPtcWG&fiB)%Hhn#nKiiu~+XGdjbe9L!viHMqqcez%qXUC|ycx8&Gr;2H+W_XvVRe5Kch`6h(h<2%{nU`mHd6{{4dC7QYc!_s*u4;&!jEI<Jd5UP6s=0`VhNzxqhlrYqxw&U}hE=DEXNY*3il}(Gsfn7Fn5l`Gh<9cXSc!Rvmx)$unV8Cnm}iPai9?EJW>SfWii%cMnwXiJhj*!DdWf5enW>v)nTL0HnRjM)h`EMkn5e3FmYa62GIx1Lbs>0EnR%LqnN)~~cZZppd5L<Nh>D3)RGEyKc(<78iK%yYW{HQXXPAhInR;e-M9Z3q'),'B')
 x=x@(n.c_[w//16,w%16,w*0+8]-8.)
 i,j=n.array([(u,v)for u in g for v in set(g[u])|{u}]).T
 d=n.bincount(i)[:,None]**-.5
 for _ in range(2):
  a=x*d;x=n.zeros_like(a);n.add.at(x,i,a[j]);x*=d
 return x.argmax(1)
