def act(s):
 x,y,u,v,i=s
 n=max(1,70-i)
 k=-600/(n*(n+1))
 d=-10*(4*n+1)/(n*(n+1))
 a=k*x+d*u if n>1 else -10*u
 b=max(0,9.81+(k*(y-.03*n)+d*(v+.3) if n>1 else -10*(v+.3)))
 r=max(1,(a*a+b*b)**.5/22)
 return a/r,b/r
