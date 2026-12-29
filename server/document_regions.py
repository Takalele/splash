"""Rectify reading-oriented layout regions and render PaddleOCR-VL results."""

from __future__ import annotations

import html
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .images import MAX_ASPECT, PADDLEOCR_MAX_PIXELS

if TYPE_CHECKING:
    from PIL import Image

    from .doclayout import Region


_TASKS = {
    "image": None,
    "header_image": None,
    "footer_image": None,
    "table": "Table Recognition:",
    "display_formula": "Formula Recognition:",
    "inline_formula": "Formula Recognition:",
    "chart": "Chart Recognition:",
    "seal": "Seal Recognition:",
}


def task_for(label: str) -> str | None:
    return _TASKS.get(label, "OCR:")


def crop_region(image: Image.Image, region: Region) -> Image.Image:
    """Warp the detector's clipped, convex quad to an upright OCR raster."""
    from PIL import Image, ImageOps

    tl, tr, br, bl = region.quad
    width = max(1, round(max(math.dist(tl, tr), math.dist(bl, br))))
    height = max(1, round(max(math.dist(tl, bl), math.dist(tr, br))))

    # Unit square -> page homography. PIL's QUAD transform is bilinear and
    # would bend lines on a page photographed at an angle.
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = region.quad
    dx, dy = x0 - x1 + x2 - x3, y0 - y1 + y2 - y3
    det = (x1 - x2) * (y3 - y2) - (x3 - x2) * (y1 - y2)
    g = (dx * (y3 - y2) - dy * (x3 - x2)) / det
    h = (dy * (x1 - x2) - dx * (y1 - y2)) / det
    a, b = x1 * (1 + g) - x0, x3 * (1 + h) - x0
    d, e = y1 * (1 + g) - y0, y3 * (1 + h) - y0

    # Recover ink just outside a tight detection, without extending through
    # the projective horizon on a severely foreshortened page.
    margin = min(8, max(2, round(min(width, height) * 0.02)))
    if margin * (abs(g) / width + abs(h) / height) >= min(1, 1 + g, 1 + h, 1 + g + h):
        margin = 0
    w, h_px = width + 2 * margin, height + 2 * margin
    # Leave room to pad very thin strips to the tower's aspect limit.
    max_side = math.isqrt(PADDLEOCR_MAX_PIXELS // MAX_ASPECT) * MAX_ASPECT
    scale = min(
        1, max_side / max(w, h_px), math.sqrt(PADDLEOCR_MAX_PIXELS / (w * h_px))
    )
    out_w, out_h = max(1, int(w * scale)), max(1, int(h_px * scale))

    # Compose the output pixel -> unit square mapping before sampling once.
    u, v = margin / width, margin / height
    du, dv = w / out_w / width, h_px / out_h / height
    coeffs = (
        a * du,
        b * dv,
        x0 - a * u - b * v,
        d * du,
        e * dv,
        y0 - d * u - e * v,
        g * du,
        h * dv,
    )
    denominator = 1 - g * u - h * v
    crop = image.transform(
        (out_w, out_h),
        Image.Transform.PERSPECTIVE,
        tuple(c / denominator for c in coeffs),
        Image.Resampling.BICUBIC,
        fillcolor="white",
    )
    # White padding rather than stretching text or sampling adjacent lines.
    if max(crop.size) > min(crop.size) * MAX_ASPECT:
        short = math.ceil(max(crop.size) / MAX_ASPECT)
        x, y = max(0, short - out_w), max(0, short - out_h)
        border = (x // 2, y // 2, x - x // 2, y - y // 2)
        return ImageOps.expand(crop, border, fill="white")
    return crop


def _escape(text: str) -> str:
    # A document can contain literal HTML, links and remote image references.
    return re.sub(r"\](?=[(:\[])", "&#93;", html.escape(text, quote=False))


_CELL = re.compile(r"<([felux])cel>")


@dataclass(slots=True)
class _Cell:
    text: str
    columns: int
    rows: int = 1

    def html(self) -> str:
        span = f' rowspan="{self.rows}"' if self.rows > 1 else ""
        if self.columns > 1:
            span += f' colspan="{self.columns}"'
        content = html.escape(self.text).replace("\n", "<br>")
        return f"<td{span}>{content}</td>"


def _table(text: str) -> str:
    # OTSL: a horizontal run starts with fcel/ecel and continues with lcel.
    # Each row beneath it in a merged rectangle uses ucel followed by xcel.
    # Keep only the preceding row's anchors, not a padded rows x columns grid.
    rows = []
    above = {}
    merged = False
    for line in text.split("<nl>"):
        if not line.strip():
            continue
        parts = _CELL.split(line)
        cells, anchors = [], {}
        col = 0
        i = 0 if parts[0].strip() else 2
        while i < len(parts):
            kind = parts[i - 1] if i else "f"
            value = parts[i].strip()
            i += 2
            width = 1
            while (
                i < len(parts) and parts[i - 1] in ("l", "x") and not parts[i].strip()
            ):
                width += 1
                i += 2
            prior = above.get(col)
            if kind in ("u", "x") and not value and prior and prior.columns == width:
                cell = prior
                cell.rows += 1
                merged = True
            else:
                cell = _Cell(value, width)
                cells.append(cell)
                merged |= width > 1
            anchors[col] = cell
            col += width
        rows.append(cells)
        above = anchors

    # Markdown tables cannot represent spans, and truncate longer body rows.
    if merged or any(len(row) != len(rows[0]) for row in rows):
        body = "\n".join(
            "<tr>" + "".join(cell.html() for cell in row) + "</tr>" for row in rows
        )
        return f"<table>\n{body}\n</table>"

    lines = []
    for row in rows:
        values = (
            _escape(cell.text).replace("|", "&#124;").replace("\n", "<br>")
            for cell in row
        )
        lines.append("| " + " | ".join(values) + " |")
    lines.insert(1, "|" + " --- |" * len(rows[0]))
    return "\n".join(lines)


def markdown(label: str, text: str) -> str:
    """One recognized block, without document-level separators."""
    text = text.strip()
    if not text:
        return ""
    if label in ("table", "chart") and _CELL.search(text):
        return _table(text)
    if label in ("display_formula", "inline_formula"):
        for left, right in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
            if text.startswith(left) and text.endswith(right):
                text = text[len(left) : -len(right)].strip()
                break
        if not text:
            return ""
        # Preserve TeX alignment ampersands; don't interpolate HTML into math.
        text = text.replace("<", r"\lt ").replace(">", r"\gt ")
        return f"${text}$" if label == "inline_formula" else f"$$\n{text}\n$$"
    text = _escape(text)
    if label in ("doc_title", "paragraph_title") and not re.match(r"#{1,6}\s", text):
        return ("# " if label == "doc_title" else "## ") + text
    return text
