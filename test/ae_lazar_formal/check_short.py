"""Check native run rows and compare its first moving segment to the independent planar kernel."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
from ae_displacement_lazar import AELazarDisplacementRecorder
from lazar_area_displacement_validation.src.lazar_surface import displacement


def direct(segment, point, nu, ell):
    a,b,c,d,burg = segment
    q,w = np.polynomial.legendre.leggauss(40)
    q=(q+1)/2
    s,t=np.meshgrid(q,q,indexing="ij")
    s,t=s[...,None],t[...,None]
    left,right=a+(c-a)*t,b+(d-b)*t
    positions = (left+s*(right-left)).reshape(-1,3)
    area = (np.cross(right-left,(1-s)*(c-a)+s*(d-b))*np.outer(w,w)[...,None]/4).reshape(-1,3)
    value=np.zeros(3)
    # Stage A kernel accepts normal +z. Rotate each Cartesian area component to +z.
    for axis in range(3):
        perm=np.roll(np.arange(3),2-axis)
        value[perm]+=displacement(point[perm],burg[perm],nu,ell,(positions[:,perm],area[:,axis]))
    return value


def check(folder):
    u=np.loadtxt(folder/"ae_displacement_lazar.dat",ndmin=2)
    pars=json.loads((folder/"parameters.json").read_text())
    audits=[json.loads(s) for s in (folder/"motion.jsonl").read_text().splitlines()]
    n=pars["short_steps"]
    assert u.shape==(n,12) and len(audits)==n and np.isfinite(u).all()
    np.testing.assert_array_equal(u[:,0],np.arange(1,n+1))
    assert np.all(np.diff(u[:,1])>0) and np.all(u[:,3]>0)
    np.testing.assert_allclose(u[:,2],1000*u[:,1],atol=1e-18)
    np.testing.assert_allclose(u[:,9:],np.cumsum(u[:,6:9],axis=0),rtol=1e-14,atol=1e-16)
    for i,r in enumerate(audits):
        assert r["step"]==i+1 and r["accepted"]>0
        identity=sum(reason=="identity" for _,_,reason in r["skipped"])
        assert u[i,4]==identity+len(r["removed"])+len(r["added"])
        assert u[i,5]==len(r["skipped"])-identity
    stress=np.loadtxt(folder/"stress_strain_dens.dat",ndmin=2)
    np.testing.assert_allclose(stress[-1,1],u[int(stress[-1,0])-1,2],rtol=1e-6)
    sample=json.loads((folder/"first_segment.json").read_text())
    seg=np.array(sample["segment"])
    x=np.array(sample["point"])
    ell,nu=pars["ell_b"],pars["state_input"]["nu"]
    ref=direct(seg,x,nu,ell)
    np.testing.assert_allclose(sample["value"],ref,atol=1e-16,rtol=1e-8)
    assert np.linalg.norm(ref)>0
    def evaluate(face):
        with tempfile.TemporaryDirectory() as tmp:
            rec=AELazarDisplacementRecorder([x],ell,nu,output_file=Path(tmp)/"u")
            try:
                return rec.record_verified_step(1,1.,[face])[0]
            finally:
                rec.close()
    rev=seg[[1,0,3,2,4]].copy()
    np.testing.assert_allclose(evaluate(rev),-ref,rtol=1e-8,atol=1e-16)
    rev[-1]*=-1
    np.testing.assert_allclose(evaluate(rev),ref,rtol=1e-8,atol=1e-16)
    np.testing.assert_array_equal(evaluate(seg[[0,1,0,1,4]]),np.zeros(3))
    result=dict(steps=n,last_row=u[-1].tolist(),reference=ref.tolist(),
                reference_error=float(np.linalg.norm(sample["value"]-ref)),accepted=sum(a["accepted"] for a in audits),
                restored=sum(a["restored"] for a in audits),topology_skipped=int(u[:,4].sum()),
                other_skipped=int(u[:,5].sum()),initial_distance_b=audits[0]["distance_begin_b"],
                min_line_b=min(min(a[k] for k in ("distance_begin_b","distance_post_topology_b","distance_integrated_b")) for a in audits),
                min_quad_b=min(a["min_quadrature_b"] for a in audits),near_checks=sum(len(a["near"]) for a in audits))
    (folder/"checks.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=="__main__":
    check(Path(sys.argv[1]))
