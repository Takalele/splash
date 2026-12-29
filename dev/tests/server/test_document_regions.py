"""Reading-oriented document crops and Markdown reconstruction."""

import unittest

from PIL import Image

from server.doclayout import Region
from server.document_regions import crop_region, markdown, task_for
from server.images import MAX_ASPECT, PADDLEOCR_MAX_PIXELS


class DocumentCropTests(unittest.TestCase):
    def test_sideways_reading_order(self):
        page = Image.new("RGB", (80, 110), "white")
        page.paste("red", (40, 10, 60, 55))
        page.paste("blue", (20, 55, 40, 100))
        region = Region("text", 0.9, ((60, 10), (60, 100), (20, 100), (20, 10)))
        crop = crop_region(page, region)
        w, h = crop.size
        self.assertGreater(w, h)
        self.assertEqual(crop.getpixel((w // 4, h // 4)), (255, 0, 0))
        self.assertEqual(crop.getpixel((3 * w // 4, 3 * h // 4)), (0, 0, 255))

    def test_perspective_center_is_intersection_of_diagonals(self):
        page = Image.new("RGB", (120, 100), "white")
        # Diagonals meet at (60, 63 1/3), not at the vertex average (60, 50).
        page.paste("black", (56, 59, 64, 68))
        region = Region("table", 0.9, ((10, 10), (110, 10), (85, 90), (35, 90)))
        crop = crop_region(page, region)
        self.assertEqual(crop.getpixel((crop.width // 2, crop.height // 2)), (0, 0, 0))

    def test_margin_recovers_ink_and_clips_at_page_edge(self):
        page = Image.new("RGB", (40, 20), "white")
        page.paste("black", (0, 0, 21, 20))
        region = Region("text", 0.9, ((0, 0), (20, 0), (20, 20), (0, 20)))
        crop = crop_region(page, region)
        middle = crop.height // 2
        self.assertEqual(crop.getpixel((0, middle)), (255, 255, 255))
        self.assertEqual(crop.getpixel((crop.width // 2 + 10, middle)), (0, 0, 0))

    def test_bounded_crops_preserve_thin_lines(self):
        for w, h in ((1024, 1024), (3000, 4), (4, 3000)):
            with self.subTest(size=(w, h)):
                page = Image.new("RGB", (w, h), "black")
                region = Region("text", 0.9, ((0, 0), (w, 0), (w, h), (0, h)))
                crop = crop_region(page, region)
                self.assertLessEqual(crop.width * crop.height, PADDLEOCR_MAX_PIXELS)
                self.assertLessEqual(max(crop.size), min(crop.size) * MAX_ASPECT)
                pixel = crop.getpixel((crop.width // 2, crop.height // 2))
                self.assertEqual(pixel, (0, 0, 0))


class DocumentMarkdownTests(unittest.TestCase):
    def test_recognition_tasks(self):
        for label in ("header_image", "footer_image", "image"):
            self.assertIsNone(task_for(label))
        for label in ("display_formula", "inline_formula"):
            self.assertEqual(task_for(label), "Formula Recognition:")
        for label in ("table", "chart", "seal"):
            self.assertEqual(task_for(label), f"{label.title()} Recognition:")
        for label in ("formula_number", "vertical_text", "figure_title", "footnote"):
            self.assertEqual(task_for(label), "OCR:")

    def test_heading_math_and_caption(self):
        self.assertEqual(markdown("doc_title", "  A & B  "), "# A &amp; B")
        self.assertEqual(markdown("paragraph_title", "Methods"), "## Methods")
        self.assertEqual(markdown("paragraph_title", "### Model"), "### Model")
        self.assertEqual(markdown("paragraph_title", "\n"), "")
        self.assertEqual(markdown("inline_formula", r"\(x^2\)"), "$x^2$")
        self.assertEqual(markdown("display_formula", "$$x &= 2$$"), "$$\nx &= 2\n$$")
        self.assertEqual(markdown("formula_number", "(12)"), "(12)")
        self.assertEqual(markdown("figure_title", "Figure 1. Data"), "Figure 1. Data")
        self.assertEqual(markdown("text", "<script>"), "&lt;script&gt;")
        self.assertNotIn("](", markdown("text", "![a](https://example.org/a.png)"))

    def test_otsl_table_without_trailing_newline(self):
        text = "<fcel>Product<fcel>Cost<nl>\n<fcel>A|B & C<ecel><nl><fcel><img><fcel>4"
        self.assertEqual(
            markdown("table", text),
            "| Product | Cost |\n| --- | --- |\n| A&#124;B &amp; C |  |\n| &lt;img&gt; | 4 |",
        )

    def test_otsl_spans_end_at_the_right_row_and_column(self):
        text = (
            "<fcel>Area<lcel><fcel>Net < 5<nl>"
            "<ucel><xcel><fcel>Q1 & Q2<nl>"
            "<fcel>North<ecel><fcel>7<nl>"
            "<ucel><fcel>West<fcel>2<nl>"
        )
        self.assertEqual(
            markdown("table", text),
            '<table>\n<tr><td rowspan="2" colspan="2">Area</td><td>Net &lt; 5</td></tr>\n'
            "<tr><td>Q1 &amp; Q2</td></tr>\n"
            '<tr><td rowspan="2">North</td><td></td><td>7</td></tr>\n'
            "<tr><td>West</td><td>2</td></tr>\n</table>",
        )

    def test_ragged_or_unstructured_output_keeps_meaningful_content(self):
        result = markdown("chart", "<fcel>Year<nl><fcel>2025<fcel>17<nl>")
        self.assertIn("<td>17</td>", result)
        self.assertEqual(markdown("table", "Total: 7 < 10"), "Total: 7 &lt; 10")
