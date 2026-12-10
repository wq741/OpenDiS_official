"""Resolve lattice images only when a supplied physical bound makes them unique."""
import numpy as np


def resolve_images(reference, target, h, periodic, bound=None, tolerance=1e-8):
    """Return continuous targets, integer shifts and a per-row classification.

    bound is an independently justified maximum absolute displacement in
    fractional coordinates along each periodic axis.
    """
    reference, target, h = map(lambda a: np.asarray(a, dtype=float), (reference, target, h))
    periodic = np.asarray(periodic, dtype=bool)
    if not np.isfinite(tolerance) or not 0 < tolerance < 0.5:
        raise ValueError("tolerance must be positive and below half a period")
    shifts = np.zeros(target.shape, dtype=np.int64)
    status = np.full(len(target), "resolved", dtype="<U32")
    if periodic.any():
        if bound is None:
            status[:] = "ambiguous_no_bound"
        else:
            bound = np.broadcast_to(np.asarray(bound, dtype=float), (3,))
            if not np.isfinite(bound).all() or np.any(bound < 0):
                raise ValueError("Fractional image bounds must be finite and nonnegative")
            fractional = np.linalg.solve(h, (target - reference).T).T[:, periodic]
            extent = bound[periodic]
            lower = np.ceil(-extent - fractional - tolerance)
            upper = np.floor(extent - fractional + tolerance)
            half = np.abs(np.abs(fractional - np.rint(fractional)) - 0.5) <= tolerance
            missing = np.any(upper < lower, axis=1)
            multiple = np.any(upper > lower, axis=1)
            status[missing] = "ambiguous_bound_conflict"
            status[multiple] = "ambiguous_multiple_images"
            status[np.any(half, axis=1)] = "ambiguous_half_period"
            valid = status == "resolved"
            shifts[np.ix_(valid, periodic)] = lower[valid].astype(np.int64)
    continuous = target + shifts @ h.T
    continuous[status != "resolved"] = np.nan
    return continuous, shifts, status


def analyze_pair(before, after, motion_bound=None, segment_bound=None, tolerance=1e-8):
    """Analyze one verified, same-order pair, without joining trajectories across steps."""
    cell0, cell1 = before.raw["cell"], after.raw["cell"]
    old = before.raw["nodes"]["positions"]
    new = after.raw["nodes"]["positions"]
    ids = before.raw["segs"]["nodeids"]
    if any(not np.array_equal(cell0[key], cell1[key]) for key in ("h", "origin", "is_periodic")):
        return {
            "after_positions": np.full(new.shape, np.nan),
            "after_lattice_shifts": np.zeros(new.shape, dtype=np.int64),
            "node_status": np.full(len(new), "ambiguous_cell_changed"),
            "segment_status": np.full(len(ids), "ambiguous_cell_changed"),
        }

    h, periodic = cell0["h"], cell0["is_periodic"]
    start, end = ids.T

    def resolve(a, b, bound):
        try:
            return resolve_images(a, b, h, periodic, bound, tolerance)
        except np.linalg.LinAlgError:
            return (np.full(b.shape, np.nan), np.zeros(b.shape, dtype=np.int64),
                    np.full(len(b), "ambiguous_singular_cell"))

    new_cont, motion_shift, node_status = resolve(old, new, motion_bound)
    old_end, old_edge_shift, old_edge_status = resolve(old[start], old[end], segment_bound)
    _, new_edge_shift, new_edge_status = resolve(new[start], new[end], segment_bound)

    valid = ((node_status[start] == "resolved") & (node_status[end] == "resolved")
             & (old_edge_status == "resolved") & (new_edge_status == "resolved"))
    # The same lattice image of the old end must be followed through time.
    consistent = np.all(motion_shift[end] + old_edge_shift - motion_shift[start] == new_edge_shift, axis=1)
    segment_status = np.full(len(ids), "ambiguous_unresolved_edge", dtype="<U32")
    segment_status[valid & ~consistent] = "ambiguous_inconsistent_quad"
    segment_status[valid & consistent] = "resolved"
    valid &= consistent
    corner_positions = np.stack(
        (old[start], old_end, new_cont[start], new_cont[end] + old_edge_shift @ h.T), axis=1
    )
    corner_shifts = np.stack(
        (np.zeros_like(old_edge_shift), old_edge_shift, motion_shift[start],
         motion_shift[end] + old_edge_shift), axis=1
    )
    corner_positions[~valid] = np.nan
    corner_shifts[~valid] = 0
    return {
        "before_positions": old,
        "after_positions": new_cont,
        "after_lattice_shifts": motion_shift,
        "node_status": node_status,
        "before_edge_status": old_edge_status,
        "after_edge_status": new_edge_status,
        "segment_status": segment_status,
        "segment_corner_positions": corner_positions,
        "segment_corner_lattice_shifts": corner_shifts,
    }
