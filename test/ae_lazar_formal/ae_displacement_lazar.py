"""Free-space Lazar output for certified, continuously lifted segment histories."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lazar_area_displacement_validation.stage_d1_nonrigid_sweep.src import bilinear_swept_surface as sweep


class AELazarDisplacementRecorder:
    def __init__(self, field_points, ell, nu, order=12, output_file="ae_displacement_lazar.dat"):
        self.points = np.array(field_points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not len(self.points):
            raise ValueError("Expected one or more 3D field points")
        if not np.all(np.isfinite(self.points)) or not np.isfinite(ell) or ell <= 0 or not -1 < nu < .5:
            raise ValueError("Invalid points or material constants")
        if not isinstance(order, int) or order < 1:
            raise ValueError("Expected a positive integer quadrature order")
        self.ell, self.nu, self.order = ell, nu, order
        self.total = np.zeros_like(self.points)
        self.last_step = None
        self.pending = None
        self.file = open(output_file, "x", encoding="utf-8")
        columns = [f"{kind}{axis}_{i}" for kind in ("du", "u")
                   for i in range(len(self.points)) for axis in "xyz"]
        self.file.write("# step time strain surfaces topology_skipped other_skipped " + " ".join(columns) + "\n")

    def record_verified_step(self, step, time, segments, topology_skipped=0):
        """Each segment contains A0,B0,A1,B1,b in a common physical image."""
        if self.pending is not None:
            raise ValueError("Unwritten previous step")
        if self.last_step is not None and step != self.last_step + 1:
            raise ValueError("Missing or repeated step")
        if not isinstance(step, int) or not np.isfinite(time) or not isinstance(topology_skipped, int) or topology_skipped < 0:
            raise ValueError("Invalid step metadata")
        delta = np.zeros_like(self.total)
        count = 0
        self.near = []
        self.first_sample = None
        self.min_quad = np.inf
        for segment in segments:
            values = np.asarray(segment, dtype=float)
            if values.shape != (5, 3) or not np.isfinite(values).all():
                raise ValueError("Invalid continuous segment history")
            a0, b0, a1, b1, burgers = values
            nodes, areas = sweep.mesh([[a0, a1, b1, b0]], self.order, self.order)
            if not areas.any():
                continue
            count += 1
            for i, point in enumerate(self.points):
                if np.any(np.all(nodes == point, axis=1)):
                    raise ValueError("Field point coincides with quadrature node")
                distance = np.linalg.norm(nodes-point,axis=1).min()
                self.min_quad = min(self.min_quad,distance)
                value = sweep.flux((nodes, -areas), point, burgers, self.ell, self.nu)
                # Trigger a quadrature comparison near a core or within one panel spacing.
                spacing = max(np.linalg.norm(b0-a0), np.linalg.norm(b1-a1),
                              np.linalg.norm(a1-a0), np.linalg.norm(b1-b0))/self.order
                if distance <= max(self.ell, spacing):
                    y,w = sweep.mesh([[a0,a1,b1,b0]],2*self.order,2*self.order)
                    if np.any(np.all(y==point,axis=1)):
                        raise ValueError("Refined quadrature point coincides with field point")
                    refined = sweep.flux((y,-w),point,burgers,self.ell,self.nu)
                    error = float(np.linalg.norm(refined-value))
                    self.near.append(dict(segment=values.tolist(), field=i, distance=float(distance),
                                          order12=value.tolist(),order24=refined.tolist(),error=error))
                    if not np.isfinite(error):
                        raise ArithmeticError("Nonfinite near-field comparison")
                if self.first_sample is None:
                    self.first_sample = dict(segment=values.tolist(),point=point.tolist(),value=value.tolist())
                delta[i] += value
        total = self.total + delta
        if not np.isfinite(total).all():
            raise ArithmeticError("Nonfinite displacement")
        self.pending = (step,time,count,topology_skipped,delta,total)
        self.total, self.last_step = total, step
        return delta

    def finish_step(self, step, strain, topology_changes, other_skipped):
        n,time,count,skipped,delta,total = self.pending
        if n != step or not np.isfinite(strain):
            raise ValueError("Invalid mechanical response")
        row = [step,time,strain,count,skipped+topology_changes,other_skipped,*delta.flat,*total.flat]
        self.file.write(" ".join(map(str, row)) + "\n")
        self.file.flush()
        self.pending = None

    def close(self):
        self.file.close()
