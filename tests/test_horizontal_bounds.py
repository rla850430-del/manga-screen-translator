import unittest

from app.renderer import RenderedBlock, allocate_horizontal_bounds


def block(bounds, expand=True, preserve=False):
    return RenderedBlock(bounds, "source", "translation", False, (0, 0, 0), (255, 255, 255),
                         widen_horizontal=expand, preserve_source=preserve)


class HorizontalBoundsTests(unittest.TestCase):
    def test_isolated_expands_to_cap(self):
        items = [block((40, 10, 60, 90))]
        allocate_horizontal_bounds(items, 100, 100)
        self.assertEqual(items[0].display_bounds, (25, 10, 75, 90))

    def test_neighbours_share_free_space(self):
        items = [block((20, 10, 40, 90)), block((50, 20, 70, 100))]
        allocate_horizontal_bounds(items, 100, 120)
        self.assertLessEqual(items[0].display_bounds[2], items[1].display_bounds[0])

    def test_preserved_original_is_protected_and_auto_shifts(self):
        items = [block((20, 10, 40, 90), preserve=True), block((44, 10, 64, 90))]
        allocate_horizontal_bounds(items, 120, 100, 2.5, True, "right")
        self.assertIsNone(items[0].display_bounds)
        left, _, right, _ = items[1].display_bounds
        self.assertGreaterEqual(left, 42)
        self.assertEqual(right - left, 50)
        self.assertEqual(items[1].horizontal_alignment, "right")

    def test_manual_keeps_center_and_respects_obstacles(self):
        items = [block((20, 10, 40, 90), False), block((44, 10, 64, 90))]
        allocate_horizontal_bounds(items, 120, 100, 2.5, False, "left")
        self.assertEqual(items[1].display_bounds, (42, 10, 79, 90))

    def test_one_times_no_expansion(self):
        items = [block((44, 10, 64, 90))]
        allocate_horizontal_bounds(items, 120, 100, 1.0)
        self.assertEqual(items[0].display_bounds, items[0].xyxy)

    def test_capture_edge_is_respected(self):
        items = [block((1, 10, 21, 90))]
        allocate_horizontal_bounds(items, 100, 100)
        self.assertEqual(items[0].display_bounds, (0, 10, 50, 90))


if __name__ == "__main__":
    unittest.main()
