"""PP-DocLayoutV4 tensor, D²RO and region selection fixtures (no weights required)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from server import doclayout


def rect(left, top, right, bottom):
    return left, top, right, top, right, bottom, left, bottom


def decode(*rows, roll=0, confidence=1):
    n = len(rows)
    logits = np.zeros((1, n, n), dtype=np.float32)
    return doclayout._decode(
        (
            np.asarray(rows, dtype=np.float32),
            np.array([n]),
            np.arange(n)[None],
            logits,
            logits,
            np.array([[roll, confidence, 0, 0, 0]]),
        ),
        (200, 300),
    )


class DocLayoutTests(unittest.TestCase):
    def test_uniform_scan_has_no_readable_regions(self):
        detector = object.__new__(doclayout.DocLayout)
        self.assertEqual(detector.detect(Image.new("RGB", (640, 840), "white")), [])

    def test_hash_rejects_replaced_weights_of_expected_length(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "inference.onnx"
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "PP-DocLayoutV4"):
                doclayout.DocLayout(path)
            with patch.object(doclayout, "_MODEL_SIZE", path.stat().st_size):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    doclayout.DocLayout(path)

    def test_rgb_interpolation_and_height_first_scales(self):
        image = Image.new("RGB", (400, 800), (0, 20, 255))
        image.paste((255, 20, 0), (200, 0, 400, 800))
        feed = doclayout._inputs(image)
        np.testing.assert_array_equal(feed["im_shape"], [[800, 800]])
        np.testing.assert_array_equal(feed["scale_factor"], [[1, 2]])
        tensor = np.asarray(feed["image"])
        self.assertEqual(tensor.shape, (1, 3, 800, 800))
        self.assertEqual(tensor.dtype, np.float32)
        # Quarter-pixel offsets at the step: INTER_CUBIC gives 58 and 197,
        # not linear's 64 and 191. Overshoot on either side saturates at u8.
        expected = np.array([[0, 58, 197, 255], [20] * 4, [255, 197, 58, 0]])
        np.testing.assert_allclose(tensor[0, :, 100, 398:402], expected / 255)

    def test_deformable_attention_interpolates_across_zero_padded_edges(self):
        import mlx.core as mx

        from server.doclayout_metal import grid_sample

        features = mx.array([[[[2.0, 4.0], [6.0, 8.0]], [[10.0, 20.0], [30.0, 40.0]]]])
        coords = mx.array(
            [[[[-1.0, -1.0], [0.0, 0.0], [0.5, 0.5], [1.0, 0.0], [2.0, 2.0]]]]
        )
        result = np.asarray(grid_sample(features, coords))
        np.testing.assert_allclose(
            result[0, :, 0], [[0.5, 5, 8, 3, 0], [2.5, 25, 40, 15, 0]]
        )

    def test_order_breaks_weak_cycle_and_groups_disconnected_queries(self):
        queries = np.array([5, 1, 4, 3, 4])
        direct = np.zeros((6, 6), np.float32)
        direct[1, 3], direct[3, 4], direct[4, 1] = 0.1, 2, 1
        relative = np.zeros_like(direct)
        relative[5, :] = 10000
        relative[:, 5] = -10000
        with np.errstate(over="raise"):
            indices = doclayout._reading_order(queries, relative, direct)
        np.testing.assert_array_equal(indices, [0, 3, 2, 4, 1])

    def test_order_uses_relative_votes_between_eligible_nodes_only(self):
        direct = np.zeros((4, 4), np.float32)
        direct[0, 3] = direct[1, 3] = direct[2, 3] = 1
        relative = np.array(
            [
                [0, 4, -4, 4],
                [-4, 0, -4, 0],
                [4, 4, 0, -4],
                [-4, 0, 4, 0],
            ],
            np.float32,
        )
        indices = doclayout._reading_order(np.arange(4), relative, direct)
        np.testing.assert_array_equal(indices, [2, 0, 1, 3])

    def test_quarter_turns_preserve_pixel_space_and_perspective(self):
        quad = ((0, 30), (55, 33), (54, 300), (2, 290))
        row = (22, 0.75, -4, 30, 55, 33, 54, 304, 2, 290)
        for angle, start in ((0, 0), (90, 3), (-90, 1), (180, 2)):
            with self.subTest(angle=angle):
                self.assertEqual(
                    decode(row, roll=angle),
                    [doclayout.Region("text", 0.75, quad[start:] + quad[:start])],
                )
        self.assertEqual(decode(row, roll=180, confidence=0.1)[0].quad, quad)

    def test_confidence_tiny_degenerate_and_empty_regions(self):
        self.assertEqual(
            decode(
                (22, 0.3, *rect(10, 20, 50, 40)),
                (22, 0.9, *rect(10, 40, 50, 45)),
                (22, 0.8, 10, 60, 50, 65, 50, 65, 10, 90),
                (22, 0.7, *rect(-100, 70, -5, 100)),
                (18, 0.9, *rect(20, 100, 160, 250)),
            ),
            [],
        )

    def test_titles_table_cells_and_inline_math_are_not_read_twice(self):
        regions = decode(
            (14, 0.95, *rect(0, 0, 200, 300)),
            (6, 0.8, *rect(10, 10, 180, 50)),
            (22, 0.9, *rect(15, 15, 60, 40)),
            (22, 0.9, *rect(10, 70, 180, 100)),
            (15, 0.8, *rect(40, 80, 60, 98)),
            (21, 0.85, *rect(10, 110, 180, 250)),
            (22, 0.9, *rect(30, 130, 100, 155)),
        )
        self.assertEqual([r.label for r in regions], ["doc_title", "text", "table"])

    def test_nms_prefers_confidence_but_preserves_parallel_skewed_lines(self):
        regions = decode(
            (22, 0.75, 10, 10, 190, 100, 185, 110, 5, 20),
            (22, 0.9, 10, 11, 190, 101, 185, 111, 5, 21),
            (22, 0.8, 10, 25, 190, 115, 185, 125, 5, 35),
        )
        self.assertEqual([r.quad[0] for r in regions], [(10, 11), (10, 25)])

    def test_illustration_can_have_text_and_can_cover_an_entire_page(self):
        image = (14, 0.7, *rect(0, 0, 200, 300))
        self.assertEqual([r.label for r in decode(image)], ["image"])
        regions = decode(
            (14, 0.95, *rect(10, 10, 190, 200)),
            (22, 0.8, *rect(50, 80, 100, 120)),
        )
        self.assertEqual([r.label for r in regions], ["image", "text"])
