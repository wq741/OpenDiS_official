"""Bridge the CPU Subcycling trace to the verified free-space surface recorder."""
from collections import Counter
from pathlib import Path
import json
import os

import numpy as np


def network(net):
    nodes, segs = net.get_nodes_data(), net.get_segs_data()
    tags = [tuple(map(int, tag)) for tag in nodes["tags"]]
    indices = {tag: i for i, tag in enumerate(tags)}
    if len(indices) != len(tags):
        raise ValueError("Duplicate node tag")
    ids = segs["nodeids"]
    if np.any(ids < 0) or np.any(ids >= len(tags)):
        raise ValueError("Invalid segment endpoint")
    edges = []
    for (i,j), b in zip(ids, segs["burgers"]):
        a,z = tags[i],tags[j]
        edges.append((a,z,tuple(b)) if a <= z else (z,a,tuple(-b)))
    return indices, nodes["positions"], edges


def distance_to_network(net, point, box):
    # For a shortest edge in an orthogonal box, its nearest copy must be
    # among the 27 translates about the closest midpoint representative.
    pos = net.get_nodes_data()["positions"]
    ids = net.get_segs_data()["nodeids"]
    if not len(ids):
        return None
    a,b = pos[ids[:,0]],pos[ids[:,1]]
    v = (b-a)-box*np.rint((b-a)/box)
    a = a-box*np.rint((a+v/2-point)/box)
    vv = np.sum(v*v,axis=1)
    best = np.inf
    for shift in np.ndindex(3,3,3):
        r = point-(a+(np.array(shift)-1)*box)
        t = np.divide(np.sum(r*v,axis=1),vv,out=np.zeros_like(vv),where=vv>0)
        best = min(best,np.linalg.norm(r-np.clip(t,0,1)[:,None]*v,axis=1).min())
    return float(best)


def driver_class(base, net_type):
    class LazarDriver(base):
        def __init__(self,*args,ae_recorder,**kwargs):
            super().__init__(*args,**kwargs)
            self.ae = ae_recorder
            self.trace = Path(os.environ["EXADIS_MOTION_TRACE"])
            self.directory = Path(self.write_dir)
            if self.trace.resolve() != (self.directory/"current.trace").resolve():
                raise ValueError("Trace must be private to this run")
            self.audit = self.directory/"motion.jsonl"

        def iterate(self,N,state):
            if self.tstep >= self.short_steps:
                return False
            return super().iterate(N,state)

        def step_begin(self,N,state):
            net = N.get_disnet(net_type)
            self.idx,self.pos,self.edges = network(net)
            self.cell = net.cell
            h = np.array(self.cell.h)
            self.box = np.diag(h)
            if (not np.array_equal(h,np.diag(self.box)) or not np.all(self.box>0)
                    or not all(self.cell.is_periodic()) or len(self.ae.points)!=1):
                raise ValueError("Expected formal orthogonal periodic cell and single field point")
            self.ends = np.array([(self.idx[a],self.idx[b]) for a,b,_ in self.edges],int).reshape(-1,2)
            self.i,self.j = self.ends.T
            self.a = self.pos[self.i].copy()
            sep = self.pos[self.j]-self.a
            self.edge = sep-self.box*np.rint(sep/self.box)
            self.ambiguous = np.any(np.abs(self.edge)>=self.box/2-1e-8,axis=1)
            self.start_distance = distance_to_network(net,self.ae.points[0],self.box)
            mid = self.a+.5*self.edge
            relative = (mid-self.ae.points[0])/self.box
            self.ambiguous |= np.any(np.abs(np.abs(relative-np.rint(relative))-.5)<1e-12,axis=1)
            self.a -= self.box*np.rint(relative)
            self.b = self.a+self.edge

        def step_post_integrate(self,N,state):
            idx,pos,edges = network(N.get_disnet(net_type))
            mult = Counter(self.edges)
            if self.idx.keys()!=idx.keys() or mult!=Counter(edges):
                raise ValueError("Connectivity changed inside integration interval")
            end = pos[[idx[tag] for tag in self.idx]] if idx else pos
            current = self.pos.copy()
            travel = np.zeros_like(current)
            self.blocks = self.restores = 0
            step = state["istep"]
            with self.trace.open(encoding="ascii") as f:
                if f.readline().split()!=["phase",str(step),"begin"]:
                    raise ValueError("Incorrect trace start")
                fields = f.readline().split()
                if len(fields)!=4 or fields[0]!="summary":
                    raise ValueError("Missing compiled RKF displacement summary")
                self.blocks,self.restores,n = map(int,fields[1:])
                if n!=len(current) or not 0<=self.restores<=self.blocks:
                    raise ValueError("Invalid RKF summary")
                seen = set()
                for _ in range(n):
                    fields = f.readline().split()
                    if len(fields)!=12 or fields[0]!="node":
                        raise ValueError("Incomplete RKF node history")
                    tag = tuple(map(int,fields[1:3]))
                    if tag in seen:
                        raise ValueError("Duplicate RKF tag")
                    seen.add(tag)
                    i = self.idx[tag]
                    start,d,fold = np.asarray(fields[3:],float).reshape(3,3)
                    gap = start+d-fold
                    if (not np.allclose(current[i],start,rtol=0,atol=1e-8) or
                        not np.allclose(gap,self.box*np.rint(gap/self.box),rtol=0,atol=1e-7)):
                        raise ValueError(f"RKF displacement closure failed for {tag}")
                    current[i],travel[i] = fold,d
                ambiguous = set()
                for line in f:
                    fields = line.split()
                    if fields == ["phase",str(step),"post_integrate"]:
                        break
                    if len(fields)!=5 or fields[0]!="ambiguous":
                        raise ValueError("Unexpected integration trace record")
                    a,b,c,d = map(int,fields[1:])
                    ambiguous.add(tuple(sorted(((a,b),(c,d)))))
                else:
                    raise ValueError("Missing post_integrate marker")
                for k,(a,b,_) in enumerate(self.edges):
                    self.ambiguous[k] |= (a,b) in ambiguous
            if len(current) and self.blocks==0:
                raise ValueError("Missing accepted substeps")
            mismatch = np.max(np.abs(current-end),axis=1)>1e-8
            self.end_distance = distance_to_network(N.get_disnet(net_type),self.ae.points[0],self.box)
            self.skips = []
            self.faces = []
            endpoint_counts = Counter((a,b) for a,b,_ in self.edges)
            for k,(a,b,burg) in enumerate(self.edges):
                if mismatch[self.i[k]] or mismatch[self.j[k]]:
                    self.skips.append([a,b,"post_RKF_position_change"])
                    continue
                if self.ambiguous[k] or endpoint_counts[a,b]!=1 or a==b:
                    self.skips.append([a,b,"image" if self.ambiguous[k] else "identity"])
                    continue
                self.faces.append((self.a[k],self.b[k],self.a[k]+travel[self.i[k]],
                                   self.b[k]+travel[self.j[k]],burg))
            self.offset = self.trace.stat().st_size
            self.ae.record_verified_step(step,state["time"],self.faces,
                                         sum(reason=="identity" for _,_,reason in self.skips))
            if step==1 and self.ae.first_sample:
                (self.directory/"first_segment.json").write_text(json.dumps(self.ae.first_sample))

        def step_topological_operations(self,N,state):
            super().step_topological_operations(N,state)
            after = Counter(network(N.get_disnet(net_type))[2])
            before = Counter(self.edges)
            removed,added = before-after,after-before
            self.topology_changes = sum(removed.values())+sum(added.values())
            with self.trace.open("rb") as f:
                f.seek(self.offset)
                events = f.read().decode("ascii").splitlines()
            with self.audit.open("a",encoding="utf8") as f:
                f.write(json.dumps(dict(step=state["istep"],accepted=self.blocks,restored=self.restores,
                    distance_begin_b=self.start_distance,distance_integrated_b=self.end_distance,
                    distance_post_topology_b=distance_to_network(N.get_disnet(net_type),self.ae.points[0],self.box),
                    min_quadrature_b=float(self.ae.min_quad) if np.isfinite(self.ae.min_quad) else None,
                    near=self.ae.near,skipped=self.skips,removed=list(removed.elements()),added=list(added.elements()),
                    topology_trace=events))+"\n")

        def step_end(self,N,state):
            super().step_end(N,state)
            self.ae.finish_step(state["istep"],state["strain"],self.topology_changes,
                                sum(reason!="identity" for _,_,reason in self.skips))
            if state["istep"] <= 2:
                self.trace.rename(self.directory/f"step_{state['istep']}.trace")
            else:
                self.trace.write_bytes(b"")

    return LazarDriver
