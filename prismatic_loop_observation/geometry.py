"""Validate the directed FCC cycles and measure their periodic separation."""
from itertools import combinations, product
import math

import numpy as np

import config as cfg


def minimum_image(delta):
    return delta - cfg.LBOX_B * np.rint(delta / cfg.LBOX_B)


def segment_distance(a, b, c, d):
    """Exact finite-segment distance via boundary and interior minimizers."""
    u, v = b - a, d - c
    uu, vv = u @ u, v @ v

    def point_distance(point, start, direction, norm2):
        dx = point - start
        return np.linalg.norm(dx - np.clip(dx @ direction / norm2, 0, 1) * direction)

    best = min(point_distance(a, c, v, vv), point_distance(b, c, v, vv),
               point_distance(c, a, u, uu), point_distance(d, a, u, uu))
    normal = np.cross(u, v)
    det = normal @ normal
    if det > 0:
        displacement = c - a
        s = np.cross(displacement, v) @ normal / det
        t = np.cross(displacement, u) @ normal / det
        if 0 <= s <= 1 and 0 <= t <= 1:
            best = min(best, np.linalg.norm(a + s * u - c - t * v))
    return float(best)


def periodic_distance(a, b, c, d):
    """Enumerate every image that can improve the first finite distance bound."""
    delta = (c + d - a - b) / 2
    lbox = cfg.LBOX_B
    image = -lbox * np.rint(delta / lbox)
    best = segment_distance(a, b, c + image, d + image)
    radius = best + (np.linalg.norm(b - a) + np.linalg.norm(d - c)) / 2
    bounds = [range(math.ceil((-radius - x) / lbox - 1e-12),
                    math.floor((radius - x) / lbox + 1e-12) + 1) for x in delta]
    for shift in product(*bounds):
        translation = lbox * np.asarray(shift)
        best = min(best, segment_distance(a, b, c + translation, d + translation))
    return best


def inspect_geometry(data):
    cell, nodes, segs = (data[key] for key in ("cell", "nodes", "segs"))
    positions = np.asarray(nodes["positions"])
    tags = np.asarray(nodes["tags"])
    ids = np.asarray(segs["nodeids"])
    burgers = np.asarray(segs["burgers"])
    planes = np.asarray(segs["planes"])
    origin = np.asarray(cell["origin"])
    if not np.allclose(cell["h"], np.eye(3) * cfg.LBOX_B, rtol=0, atol=1e-8):
        raise ValueError("Expected a 3 um cubic box")
    if not np.array_equal(cell["is_periodic"], [1, 1, 1]) or not np.isfinite(origin).all():
        raise ValueError("Expected a finite origin and three periodic axes")
    if (positions.shape != (len(tags), 3) or tags.shape != (len(positions), 2)
            or len(np.unique(tags, axis=0)) != len(tags)
            or not np.isfinite(positions).all()
            or ids.shape != (len(positions), 2) or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= len(positions))
            or burgers.shape != (len(ids), 3) or planes.shape != (len(ids), 3)):
        raise ValueError("Invalid node or segment arrays for a closed-loop network")
    if (not np.all(np.bincount(ids[:, 0], minlength=len(positions)) == 1)
            or not np.all(np.bincount(ids[:, 1], minlength=len(positions)) == 1)):
        raise ValueError("Every loop node must have one incoming and one outgoing segment")

    outgoing = dict(zip(ids[:, 0], range(len(ids))))
    visited = set()
    outlines, rings = [], []
    directions = np.asarray(cfg.FCC_DIRECTIONS) / np.sqrt(2.0)
    used = set()
    for first in range(len(positions)):
        if first in visited:
            continue
        node = first
        rows = []
        while node not in visited:
            visited.add(node)
            row = outgoing[node]
            rows.append(row)
            node = ids[row, 1]
        if node != first:
            raise ValueError("Directed path did not close at its starting node")
        vectors = minimum_image(positions[ids[rows, 1]] - positions[ids[rows, 0]])
        lengths = np.linalg.norm(vectors, axis=1)
        if (np.any(lengths <= 0) or np.any(lengths > cfg.MAXSEG + 1e-8)
                or not np.allclose(vectors.sum(axis=0), 0, atol=1e-8)):
            raise ValueError("Invalid periodic closure or segment length")
        b = burgers[rows[0]]
        matches = np.flatnonzero(np.linalg.norm(directions + b, axis=1) < 1e-8)
        if (len(matches) != 1 or matches[0] in used or not np.allclose(burgers[rows], b)
                or not np.allclose(vectors @ b, 0, atol=1e-8)):
            raise ValueError("Expected one loop normal to each of the six generator Burgers directions")
        used.add(matches[0])
        unit = vectors / lengths[:, None]
        normals = planes[rows]
        if (not np.allclose(np.linalg.norm(normals, axis=1), 1)
                or not np.allclose(normals @ b, 0, atol=1e-8)
                or not np.allclose(np.sum(normals * unit, axis=1), 0, atol=1e-8)):
            raise ValueError("Invalid glide-plane normals")
        turns = np.flatnonzero(np.linalg.norm(unit - np.roll(unit, 1, axis=0), axis=1) > 1e-8)
        points = positions[first] + np.vstack((np.zeros(3), np.cumsum(vectors, axis=0)))[:-1]
        if len(turns) != 4:
            raise ValueError("Expected four rhombus corners")
        corners = points[turns]
        edges = np.roll(corners, -1, axis=0) - corners
        sides = np.linalg.norm(edges, axis=1)
        counts = np.diff(np.r_[turns, turns[0] + len(rows)])
        if (not np.allclose(edges[:2], -edges[2:], atol=1e-8)
                or not np.allclose(sides, sides[0], atol=1e-8)
                or not np.isclose(abs(edges[0] @ edges[1]) / sides[0]**2, 1/3)
                or not all(cfg.EDGE_B[0] - 1e-8 <= side <= cfg.EDGE_B[1] + 1e-8 for side in sides)
                or not np.array_equal(counts, np.ceil(sides / cfg.MAXSEG - 1e-12))
                or np.any(np.ptp(corners, axis=0) >= cfg.LBOX_B)):
            raise ValueError("FCC rhombus shape, size, discretization or self-image extent failed")
        outlines.append(corners)
        rings.append(dict(loop=len(rings) + 1, burgers_b=b.tolist(), edge_lengths_um=(sides * cfg.B_MAG * 1e6).tolist(),
                          segments_per_edge=counts.tolist(), nodes=len(rows), segments=len(rows), segment_rows=rows,
                          corners_unwrapped_um=(corners * cfg.B_MAG * 1e6).tolist(),
                          center_wrapped_um=((origin + (corners.mean(axis=0) - origin) % cfg.LBOX_B)
                                             * cfg.B_MAG * 1e6).tolist(),
                          line_length_m=float(lengths.sum() * cfg.B_MAG)))
    if len(rings) != cfg.NUM_LOOPS:
        raise ValueError(f"Expected six closed loops, found {len(rings)}")

    distances = []
    for i, j in combinations(range(len(outlines)), 2):
        a, b = outlines[i], outlines[j]
        distance = min(periodic_distance(p, q, r, s) for p, q in zip(a, np.roll(a, -1, axis=0))
                       for r, s in zip(b, np.roll(b, -1, axis=0)))
        distances.append(dict(loops=[i + 1, j + 1], distance_b=distance, distance_m=distance * cfg.B_MAG))
    closest = min(distances, key=lambda row: row["distance_b"])
    if closest["distance_b"] < cfg.MIN_CLEARANCE_B:
        raise ValueError(f"Initial clearance below {cfg.MIN_CLEARANCE_B:g} b: {closest}")
    line_length = sum(ring["line_length_m"] for ring in rings)
    return dict(rings=rings, nodes=len(positions), segments=len(ids), box_m=[cfg.BOX_M] * 3,
                total_line_length_m=line_length, density_m2=line_length / cfg.BOX_M**3,
                closest_pair=closest, pair_distances=distances, clearance_threshold_b=cfg.MIN_CLEARANCE_B,
                nodes_outside_primary_cell=int(np.count_nonzero(
                    np.any((positions < origin) | (positions >= origin + cfg.LBOX_B), axis=1))))
