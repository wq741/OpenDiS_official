"""Lazar (52) contracted with b and the oriented unit disk normal."""
import math
import numpy as np


def third_coefficients(s, ell):
    """Return d(Delta A)/dR and (A'' - A'/R)/R from Appendix A."""
    trace = np.empty_like(s)
    shear = np.empty_like(s)
    small = s < 0.5
    x = s[~small]
    ex = np.exp(-x)
    trace[~small] = -2*(1-(1+x)*ex)/x**2
    shear[~small] = -(1+6*np.expm1(-x)/x**2+(2+6/x)*ex)/x**2
    # Dimensionless A/ell = 2 + sum(c_m s^m), m >= 2.
    x = s[small]
    trace_series = []
    shear_series = []
    for m in range(3, 21):
        c = 2*(-1)**m/math.factorial(m+1)
        trace_series.append(c*m*(m+1)*(m-2))
        shear_series.append(c*m*(m-2))
    trace[small] = np.polynomial.polynomial.polyval(x, trace_series)
    shear[small] = np.polynomial.polynomial.polyval(x, shear_series)
    return trace/ell**2, shear/ell**2


def displacement(x, b, nu, ell, mesh, orientation=1):
    y, weights = mesh
    normal = np.array([0., 0., orientation])
    delta = x-y
    r = np.linalg.norm(delta, axis=1)
    h = delta/r[:, None]
    trace, shear = third_coefficients(r/ell, ell)
    hb, hn, bn = h@b, h@normal, b@normal
    pair = hn[:, None]*b + hb[:, None]*normal
    third = shear[:, None]*(pair+bn*h) + ((trace-5*shear)*hb*hn)[:, None]*h
    kernel = trace[:, None]*(pair-bn*h) + (bn*trace[:, None]*h-third)/(1-nu)
    return np.sum(weights[:, None]*kernel, axis=0)/(8*np.pi)
