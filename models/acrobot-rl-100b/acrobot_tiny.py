def act(s):
 x,y,z,w,u,v=s
 return 2*int(y*(-112-130*z)+w*(-90-29*x)+u*(-148+171*z)+v*(170+43*x)>0)
