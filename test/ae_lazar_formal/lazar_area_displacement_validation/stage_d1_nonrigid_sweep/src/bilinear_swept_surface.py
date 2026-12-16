import numpy as np
from .nonrigid_loop import surface,rule
from .lazar_a_snapshot import third_coefficients


def mesh(faces,ns,nt,lo=0.,hi=1.):
    s,ws = rule(ns)
    t,wt = rule(nt)
    y,area = [],[]
    for face in faces:
        pos,jac = surface(face,s[:,None],(lo+(hi-lo)*t)[None,:])
        y.append(pos.reshape(-1,3))
        area.append((jac*(ws[:,None]*wt*(hi-lo))[...,None]).reshape(-1,3))
    return np.concatenate(y),np.concatenate(area)


def contributions(mesh,x,b,ell,nu=.3):
    """Stage A eq. (52), contracting the directed weight at each node."""
    y,area = mesh
    r = np.linalg.norm(x-y,axis=1)
    h = (x-y)/r[:,None]
    trace,shear = third_coefficients(r/ell,ell)
    hn,hb,bn = np.sum(h*area,axis=1),h@b,area@b
    pair = hn[:,None]*b+hb[:,None]*area
    third = shear[:,None]*(pair+bn[:,None]*h)+((trace-5*shear)*hb*hn)[:,None]*h
    return (trace[:,None]*(pair-bn[:,None]*h)+((trace*bn)[:,None]*h-third)/(1-nu))/(8*np.pi)


def flux(mesh,x,b,ell,nu=.3):
    return contributions(mesh,x,b,ell,nu).sum(axis=0)
