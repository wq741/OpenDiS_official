from unittest import TestCase

import numpy as np

from snapshot_recorder.snapshot_comparator import compare
from test_snapshot import network, pair


class ComparatorTests(TestCase):
    def changes(self, after):
        return compare(*pair(new=after))

    def test_equal(self):
        self.assertTrue(compare(*pair()).physical_equivalent)
        self.assertEqual(compare(*pair()).errors, [])

    def test_node_count_and_changed_tags(self):
        new = network()
        for key in new["nodes"]:
            new["nodes"][key] = np.concatenate([new["nodes"][key], new["nodes"][key][-1:]])
        new["nodes"]["tags"][-1] = [4, 7]
        types = {issue["type"] for issue in self.changes(new).errors}
        self.assertEqual(types, {"node_count", "tags_changed"})
        new["nodes"]["tags"][-1] = [0, 7]
        self.assertEqual(self.changes(new).errors[0]["type"], "duplicate_tags")

    def test_changed_tags_at_same_count(self):
        new = network()
        new["nodes"]["tags"][0] = [9, 7]
        types = {issue["type"] for issue in self.changes(new).errors}
        self.assertIn("tags_changed", types)
        self.assertIn("directed_connectivity", types)

    def test_node_reorder_preserves_physical_connectivity(self):
        new = network()
        for key in new["nodes"]:
            new["nodes"][key] = new["nodes"][key][[1, 0, 2]]
        new["segs"]["nodeids"] = np.array([1, 0, 2])[new["segs"]["nodeids"]]
        result = self.changes(new)
        self.assertEqual([issue["type"] for issue in result.errors], ["node_order"])
        self.assertTrue(result.physical_equivalent)

    def test_segment_count_and_connectivity(self):
        new = network()
        new["segs"]["nodeids"][1] = [1, 2]
        self.assertIn("directed_connectivity", {issue["type"] for issue in self.changes(new).errors})
        for key in new["segs"]:
            new["segs"][key] = new["segs"][key][:1]
        self.assertIn("segment_count", {issue["type"] for issue in self.changes(new).errors})

    def test_burgers_changed(self):
        new = network()
        new["segs"]["burgers"][0, 0] = 2
        result = self.changes(new)
        self.assertFalse(result.physical_equivalent)
        self.assertEqual(result.errors[0]["type"], "burgers_changed")

    def test_endpoint_reversal_requires_burgers_reversal(self):
        new = network()
        new["segs"]["nodeids"][0] = new["segs"]["nodeids"][0, ::-1]
        self.assertFalse(self.changes(new).physical_equivalent)
        new["segs"]["burgers"][0] *= -1
        result = self.changes(new)
        self.assertTrue(result.physical_equivalent)
        self.assertEqual(result.errors[0]["type"], "directed_connectivity")

    def test_plane_changes_are_separate(self):
        new = network()
        new["segs"]["planes"][1] *= -1
        result = self.changes(new)
        self.assertEqual(result.errors, [])
        self.assertTrue(result.plane_changes[0]["exact_sign_flip"])
        self.assertEqual(result.plane_changes[0]["after_row"], 1)

    def test_constraint_changes_use_full_tag(self):
        new = network()
        new["nodes"]["constraints"][1] = 6
        result = self.changes(new)
        self.assertEqual(result.errors, [{"type": "constraint_changed", "tag": (1, 7), "before": 1, "after": 6}])

    def test_repeated_segments_keep_multiplicity(self):
        new = network()
        for key in new["segs"]:
            new["segs"][key][1] = new["segs"][key][0]
        self.assertFalse(self.changes(new).physical_equivalent)
