import numpy as n,base64
W=n.unpackbits(n.frombuffer(base64.b85decode('N#46N+O7GsJg(2?Z_7OV!#qzd+XnYCoKYqWImZF%?dQ!RpKl~~x25xABX)guI;9_#_fd`6rcofon0TX}esuS__VVqspL)0cndWYNn3a0xxs`2o=U5R}7pcAVrO&h9NZj+u@nQd~UzBG3r@cr2>6XSm*s<mh`r?bK3Fl{fsXF9u!b|NtJ5EfSSI}zD6uk?&;|}n8qNqBc8t#jzo62~5k4(R($n<OeeUr+s^Q!%h=H)ZG8$#~^6wVgW#g67*j8J@=`PR?QTdk~mi`D9fu1j*D?j!?H`^NC!zG06O)PLd<AxqvLDf1fsd4WTYfWz>B;6za$t~v-!R{;t5|A2?E565@ave{B)Xm=cbL<B$c5&`vp!!~Cs-aq0nPoMr4Id2V-a-1LW(4&euydQY5OSE#|A>in5C=P<WH+5^b?BWnV0)!w;bU3#i|JDir2mUz0ihL4>+>HbM{&9c*j(r{f_&2dN`oX{)Mrh!F*c{TMCHl1?g)$%@0Sl2wiA62)`NlAI_z^F_?}hq{?+E~N_+x?B6CZeg-(j)gVEh5c3-*K8uC*Muu%T@qx1qzbc9@or{7fU{&$V2UI)k&ma&gT&cDVLA<y?=(JJ&sA!M&!M5Yki0if+l_rl%ZKcYDrvm#R&i(s~%OJDTzL)puB`+)uoo{?EAAsq%6n9144f1!Al@1A!<Z3?QMwC)eduwUMtZ9mQ3v^R>I%cS0f9_qzN*fcvZIC<#@?5xAm?UM2khIO)&ZQ^{MF+iJCPg9y<lwWv)p<&aloV_gEJ|LP12H6NZ}yN*lhX18ATvub`pH+fH}4-lV-ce$DymT-^CrBC?7b}zmv(Ur<-&xeBV;-Z1?w=%Yux3;X?p3<&2pIsZF>I${hwB!Eh$ab0aLb>XRUoAEA`+2^k*yNwqFr}Q^+dx;Yk;$`KH4y%z?`U6Ku~WrK0r*0|_XnCGywCN?<2(aTG#CFrV*LODOaD+8K>hzf-hdbkPsc+JZt+$A^Gk!gKjhhm--pl2RlhFEf7SQ^e;`i!|M|*`gmk~)|2B-z|Hsw)<wNKNuSj_=`_T=cuv4G(r?dFnT^Q&{9;3jkxfiQ!3;qB|A|EdPi4V}!US_<nwX^%uz7=pjI&=Ub7q_l0#t2loYhds14Mrb`J|p0K>kIE(6^!&CFZP|^;zMG(fWJx!!QId&KmPb2zsK+SKNK^2bTQ>{uXvx1r9%Jh@Im;S#rx(z)9hwC>VB{BZ?64#7)ikru0uxw2U6jo$7i)W7k?A<4EwX2YD@HGEOD3>2DiS4TI0q+UfaMaTDLB*>fiI`ZE-JM$|>|un17$2D1Lu&@E(2sghQcyfK(@laqHzYpUdtm#zCyKcJks?{E#>~vY%N`%m*X?LZ%P6bFSOTZ#WjdC!?dp_9MyHu?N9(s6R^k7l+ON6)Yjug*@e7H|NYd0ovch#2HDMAI}{KxA+pS-29)&WPCqxb=A<XOhNW7<a{&FZ|Hl29}CCQqbNM=4R#9u|DalUoP7$;p+)+#@8gMviHG>7lgD4Ix+H&vUZ4'),'B'))[:9612].reshape(-1,3)@[4,2,1]-4
def predict(x):
 i=0
 def w(a,b,s=8):
  nonlocal i
  i+=a*b
  return W[i-a*b:i].reshape(a,b)/s
 def l(x):return (x-x.mean(-1,keepdims=True))/(x.var(-1,keepdims=True)+1e-5)**.5
 x=n.asarray(x).reshape(-1,4,7,4,7).transpose(0,1,3,2,4).reshape(-1,16,49)/255@w(49,12,16)+w(16,12)
 for _ in range(2):
  q,k,v=(x@w(12,36)).reshape(-1,16,3,3,4).transpose(2,0,3,1,4)
  a=n.exp(q@k.swapaxes(2,3)/2)
  x=l(x+(a/a.sum(-1,keepdims=True)@v).transpose(0,2,1,3).reshape(x.shape)@w(12,12))
  x=l(x+n.maximum(x@w(12,24),0)@w(24,12))
 return (x.mean(1)@w(12,10,2)).argmax(1)
