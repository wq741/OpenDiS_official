"""Compare the raw representation and the physical orientation of segments."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Comparison:
    errors: list = field(default_factory=list)
    plane_changes: list = field(default_factory=list)
    physical_equivalent: bool | None = None

    def fail(self, kind, **details):
        self.errors.append({"type": kind, **details})


def tag_rows(snapshot):
    return [tuple(row) for row in snapshot.raw["nodes"]["tags"].tolist()]


def segment_records(snapshot):
    burgers = snapshot.raw["segs"]["burgers"].tolist()
    return [(tuple(a), tuple(b), tuple(vector))
            for (a, b), vector in zip(snapshot.endpoint_tags.tolist(), burgers)]


def physical_record(record):
    a, b, vector = record
    reverse = (b, a, tuple(-v for v in vector))
    return min(record, reverse)


def differences(left, right):
    return {"removed": list((left - right).items()), "added": list((right - left).items())}


def describe_changed_segments(snapshot, records, changed_arcs):
    segments = snapshot.raw["segs"]
    return [{"row": i, "endpoints": record[:2], "burgers": record[2],
             "nodeids": segments["nodeids"][i].tolist(), "plane": segments["planes"][i].tolist()}
            for i, record in enumerate(records) if record[:2] in changed_arcs]


def validate_structure(snapshot, result, side):
    issues = list(snapshot.validation_errors())
    if not issues:
        tags = tag_rows(snapshot)
        duplicates = [tag for tag, count in Counter(tags).items() if count > 1]
        if duplicates:
            issues.append({"type": "duplicate_tags", "tags": duplicates})
        ids = snapshot.raw["segs"]["nodeids"]
        bad = np.flatnonzero(np.any((ids < 0) | (ids >= len(tags)), axis=1))
        if len(bad):
            issues.append({"type": "invalid_nodeids", "rows": bad.tolist(), "nodeids": ids[bad].tolist()})
    result.errors.extend(dict(issue, stage=side) for issue in issues)


def compare(before, after):
    result = Comparison()
    first = before.metadata
    second = after.metadata
    if (first["istep"] != second["istep"] or first["stage"] != "step_begin"
            or second["stage"] != "step_post_integrate"):
        result.fail("pair_mismatch", before=first, after=second)
    if first["integrator"] != second["integrator"]:
        result.fail("integrator_changed", before=first["integrator"], after=second["integrator"])
    validate_structure(before, result, "step_begin")
    validate_structure(after, result, "step_post_integrate")
    if result.errors:
        return result

    tags0, tags1 = tag_rows(before), tag_rows(after)
    if len(tags0) != len(tags1):
        result.fail("node_count", before=len(tags0), after=len(tags1))
    if set(tags0) != set(tags1):
        result.fail("tags_changed", **differences(Counter(tags0), Counter(tags1)))
    elif tags0 != tags1:
        result.fail("node_order", rows=[(i, x, y) for i, (x, y) in enumerate(zip(tags0, tags1)) if x != y])

    constraints0 = dict(zip(tags0, before.raw["nodes"]["constraints"][:, 0].tolist()))
    constraints1 = dict(zip(tags1, after.raw["nodes"]["constraints"][:, 0].tolist()))
    for tag in sorted(constraints0.keys() & constraints1.keys()):
        if constraints0[tag] != constraints1[tag]:
            result.fail("constraint_changed", tag=tag, before=constraints0[tag], after=constraints1[tag])

    records0, records1 = segment_records(before), segment_records(after)
    if len(records0) != len(records1):
        result.fail("segment_count", before=len(records0), after=len(records1))
    arcs0, arcs1 = Counter(row[:2] for row in records0), Counter(row[:2] for row in records1)
    directed0, directed1 = Counter(records0), Counter(records1)
    physical0, physical1 = Counter(map(physical_record, records0)), Counter(map(physical_record, records1))
    result.physical_equivalent = physical0 == physical1
    if arcs0 != arcs1:
        result.fail("directed_connectivity", **differences(arcs0, arcs1))
    elif directed0 != directed1:
        result.fail("burgers_changed", **differences(directed0, directed1))
    if physical0 != physical1:
        result.fail("physical_segments_changed", **differences(physical0, physical1))
    if directed0 != directed1:
        changed_arcs = {record[:2] for record in (directed0 - directed1) | (directed1 - directed0)}
        result.fail("segment_details", before=describe_changed_segments(before, records0, changed_arcs),
                    after=describe_changed_segments(after, records1, changed_arcs))
    if directed0 == directed1 and records0 != records1:
        result.fail("segment_order", rows=[
            (i, x, y) for i, (x, y) in enumerate(zip(records0, records1)) if x != y
        ])

    rows0, rows1 = defaultdict(list), defaultdict(list)
    for i, record in enumerate(records0):
        rows0[record].append(i)
    for i, record in enumerate(records1):
        rows1[record].append(i)
    planes0, planes1 = before.raw["segs"]["planes"], after.raw["segs"]["planes"]
    for record, left in rows0.items():
        right = rows1.get(record, [])
        if left == right or len(left) == len(right) == 1:
            for i, j in zip(left, right):
                p, q = planes0[i], planes1[j]
                if not np.array_equal(p, q):
                    result.plane_changes.append({
                        "type": "plane_changed", "endpoints": record[:2], "before_row": i,
                        "after_row": j, "before": p.tolist(), "after": q.tolist(),
                        "exact_sign_flip": bool(np.array_equal(p, -q)),
                    })
        elif right:
            result.plane_changes.append({
                "type": "plane_pairing_ambiguous", "endpoints": record[:2],
                "before_rows": left, "after_rows": right,
            })
    return result
