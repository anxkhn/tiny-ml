import numpy as n
w=n.array([-479, -98308, 100674, 101488, 70655, 75611, 43212, 87457, -74404, 52686, -3526, 1181, 496, -75588, -616, 59673, -409, -51342, -40104, -40260]).reshape(-1,2)/1e5
def f(z):return z@w[:2]+(z@w[2:6].T)**3@w[6:]
def step(z,h=.1):
 z=n.asarray(z);a=f(z);b=f(z+h*a/2);c=f(z+h*b/2)
 return z+h/6*(a+2*b+2*c+f(z+h*c))
