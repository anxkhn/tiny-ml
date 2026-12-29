def act(obs):
 x,y,v=map(float,obs)
 return max(-2,min(2,-15.96*y-4.14*v if x>0.77 else (v+1.79*y)*(32.81*(1-x)-v*v+0.63*y*v)*8))
