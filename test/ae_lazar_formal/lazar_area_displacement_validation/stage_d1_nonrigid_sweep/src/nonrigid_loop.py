import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy.special import roots_legendre

B = np.array([.6,-.8,1.1])
POINTS = np.array([[2.2,.3,.4],[-1.8,1.1,.7],[.2,-2,.5],[1.5,1.3,-.8],[-.4,.6,2.2]])
LENGTHS = [.2,.5,1.]


def loop():
    phi = np.arange(16)*2*np.pi/16
    old = np.column_stack((np.cos(phi),np.sin(phi),0*phi))
    travel = np.column_stack((.12*np.sin(2*phi+.2),.1*np.cos(3*phi-.3),
                              .18*(1+.35*np.sin(phi+.4))))
    new = old+travel
    return np.stack((old,new,np.roll(new,-1,axis=0),np.roll(old,-1,axis=0)),axis=1)


def rule(n):
    u,w = roots_legendre(n)
    return (1+u)/2,w/2


def surface(face,s,t):
    a,b,c,d = face
    twist = c-d-b+a
    rs = d-a+t[...,None]*twist
    rt = b-a+s[...,None]*twist
    return a+t[...,None]*(b-a)+s[...,None]*rs,np.cross(rt,rs)


def distance(face,x):
    """Minimum on four straight edges and all interior stationary candidates."""
    def edge(p,q):
        v = q-p
        return np.linalg.norm(p+np.clip((x-p)@v/(v@v),0,1)*v-x)
    a,b,c,d = face
    values = [edge(p,q) for p,q in zip(face,np.roll(face,-1,axis=0))]
    # At fixed t, squared distance to unbounded segment line = P-Q^2/H.
    u = [Poly([i,j]) for i,j in zip(a-x,b-a)]
    v = [Poly([i,j]) for i,j in zip(d-a,c-d-b+a)]
    p = sum(z*z for z in u)
    q = sum(i*j for i,j in zip(u,v))
    h = sum(z*z for z in v)
    derivative = p.deriv()*h*h-2*q*q.deriv()*h+q*q*h.deriv()
    for root in derivative.roots():
        if abs(root.imag)<1e-9 and 0<root.real<1:
            t = root.real
            s = -q(t)/h(t)
            if 0<s<1:
                y,_ = surface(face,np.asarray(s),np.asarray(t))
                values.append(np.linalg.norm(y-x))
    return min(values)


def boundary_rows():
    rows = []
    for k in range(16):
        j = (k+1)%16
        rows.extend([(k,'travel',k,16+k,1),(k,'new',16+k,16+j,1),
                     (k,'travel',16+j,j,-1),(k,'old',j,k,-1)])
    return rows
