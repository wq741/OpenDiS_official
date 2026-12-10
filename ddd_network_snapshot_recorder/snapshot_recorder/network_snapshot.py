"""Owned snapshots using the current pyexadis export_data schema."""
from dataclasses import dataclass
from operator import index

import numpy as np


FIELDS = {
    "cell": {"h": (3, 3), "origin": (3,), "is_periodic": (3,)},
    "nodes": {"tags": (None, 2), "positions": (None, 3), "constraints": (None, 1)},
    "segs": {"nodeids": (None, 2), "burgers": (None, 3), "planes": (None, 3)},
}


@dataclass
class Snapshot:
    metadata: dict
    raw: dict

    @classmethod
    def capture(cls, export, state, stage, integrator):
        if stage not in ("step_begin", "step_post_integrate", "post_topology"):
            raise ValueError(f"Unknown snapshot stage {stage!r}")
        raw = {}
        for group in FIELDS:
            raw[group] = {}
            for name, value in export.get(group, {}).items():
                array = np.array(value, copy=True)
                if array.dtype.hasobject:
                    raise TypeError(f"{group}.{name} cannot be stored without pickle")
                array.setflags(write=False)
                raw[group][name] = array
        metadata = {
            "istep": index(state["istep"]),
            "time": float(state.get("time", 0.0)),
            "dt": None if state.get("dt") is None else float(state["dt"]),
            "strain": float(state["strain"]),
            "stage": stage,
            "integrator": integrator,
        }
        if stage == "post_topology":
            metadata.update(phase=stage, response_updated=False)
        return cls(metadata, raw)

    @property
    def segment_rows(self):
        return np.arange(len(self.raw["segs"]["nodeids"]), dtype=np.int64)

    @property
    def box_lengths(self):
        return np.linalg.norm(self.raw["cell"]["h"], axis=0)

    @property
    def endpoint_tags(self):
        tags = self.raw["nodes"]["tags"]
        ids = self.raw["segs"]["nodeids"]
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= len(tags)):
            raise ValueError("Invalid segment nodeids")
        return tags[ids]

    def validation_errors(self):
        for group, fields in FIELDS.items():
            rows = None
            for name, shape in fields.items():
                field = f"{group}.{name}"
                array = self.raw[group].get(name)
                if array is None:
                    yield {"type": "missing_field", "field": field}
                    continue
                if array.ndim != len(shape) or any(
                    expected is not None and actual != expected
                    for actual, expected in zip(array.shape, shape)
                ):
                    yield {"type": "invalid_shape", "field": field, "shape": array.shape}
                    continue
                if shape[0] is None:
                    if rows is not None and len(array) != rows:
                        yield {"type": "row_count", "field": field, "actual": len(array), "expected": rows}
                    rows = len(array)
                kinds = "iu" if name in ("tags", "nodeids", "constraints") else "fiub"
                if array.dtype.kind not in kinds:
                    yield {"type": "invalid_dtype", "field": field, "dtype": str(array.dtype)}
                    continue
                bad = ~np.isfinite(array)
                if bad.any():
                    yield {"type": "nonfinite", "field": field, "indices": np.argwhere(bad).tolist()}
                if name == "is_periodic" and not np.isin(array, (0, 1)).all():
                    yield {"type": "invalid_periodic_flags", "field": field, "values": array.tolist()}
        for key in ("time", "dt", "strain"):
            value = self.metadata[key]
            if value is not None and not np.isfinite(value):
                yield {"type": "nonfinite_metadata", "field": key, "value": str(value)}
