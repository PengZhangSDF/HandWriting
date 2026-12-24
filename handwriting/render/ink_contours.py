# SPDX-License-Identifier: AGPL-3.0-only
"""Smooth, opaque handwriting shared by the A4 preview and both exports."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
from PySide6.QtGui import QImage, QPainter, QPainterPath, QTransform
from PySide6.QtCore import Qt


def outline(mask, target, scale):
    """Trace at model resolution, before any reduction to screen pixels."""
    field = cv2.copyMakeBorder(np.asarray(mask), 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    level = 80
    contours, _ = cv2.findContours(np.uint8(field >= level), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
    path = QPainterPath()
    path.setFillRule(Qt.OddEvenFill)  # preserve counters, e.g. in 'a' and 'o'
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if len(contour) < 6 or min(w, h) < 2:
            path.addEllipse(x-2, y-2, w, h)
            continue
        # Estimate the level crossing between boundary pixels and their
        # neighbours. Smooth along the closed stroke, never across its width.
        points = contour[:, 0, :].astype(np.float32)
        x, y = contour[:, 0, :].T
        directions = np.float32([[1, 0], [-1, 0], [0, 1], [0, -1]])
        outside = field[y[:, None] + directions[:, 1].astype(int),
                        x[:, None] + directions[:, 0].astype(int)]
        v = field[y, x, None].astype(np.float32)
        t = np.where(outside < level, (v-level)/np.maximum(1, v-outside), 0)
        points += (t @ directions) / np.maximum(1, (outside < level).sum(1, keepdims=True))
        points -= 1.5  # remove border and move to pixel centres
        smooth = cv2.GaussianBlur(np.pad(points, ((3, 3), (0, 0)), mode='wrap'),
                                  (1, 7), 1.1)[3:-3]
        knots = cv2.approxPolyDP(smooth, .30, True)[:, 0, :]
        if len(knots) < 3:
            knots = points
        # Periodic cubic Bezier segments with a common tangent at each knot.
        prev, nxt = np.roll(knots, 1, axis=0), np.roll(knots, -1, axis=0)
        spans = np.linalg.norm(nxt-knots, axis=1, keepdims=True)
        tangent = (nxt-prev) / np.maximum(.01, spans + np.roll(spans, 1, axis=0))
        controls = np.hstack((knots + tangent*spans/3,
                              nxt - np.roll(tangent, -1, axis=0)*spans/3, nxt))
        path.moveTo(*knots[0].tolist())
        for segment in controls.tolist():
            path.cubicTo(*segment)
        path.closeSubpath()
    bounds = path.boundingRect()
    if bounds.isEmpty():
        raise ValueError('没有可见的笔画，请调大笔画粗细')
    left, top, right, bottom = target
    scale = min(scale, (right-left)/bounds.width(), (bottom-top)/bounds.height())
    if getattr(mask,'info',{}).get('ink_centered'):
        left += ((right-left)-bounds.width()*scale)/2
    transform = QTransform().translate(left, top).scale(scale, scale)
    return transform.translate(-bounds.left(), -bounds.top()).map(path)


@dataclass
class InkPage:
    size: tuple
    path: QPainterPath
    color: str
    paper: Image.Image | None = None
    transparent: bool = False
    preview_only: bool = False

    def raster(self, size=None, box=None):
        """Sample curves at the destination resolution. Do not dither ink."""
        size = size or self.size
        left, top, right, bottom = box or (0, 0, *self.size)
        mask = QImage(*size, QImage.Format_Grayscale8)
        mask.fill(0)
        painter = QPainter(mask)
        painter.scale(size[0]/(right-left), size[1]/(bottom-top))
        painter.translate(-left, -top)
        # Coverage is used only to retain fine strokes in small thumbnails.
        small = size[0] < right-left
        painter.setRenderHint(QPainter.Antialiasing, small)
        painter.fillPath(self.path, Qt.white)
        painter.end()
        ink = Image.frombytes('L', size, bytes(mask.constBits()), 'raw', 'L', mask.bytesPerLine())
        if small:
            ink = ink.point(lambda v: 255 if v >= 68 else 0)
        if self.paper is not None:
            page = self.paper.resize(size, Image.Resampling.LANCZOS, box=box)
        elif self.transparent:
            page = Image.new('RGBA', size, (0, 0, 0, 0))
        else:
            page = Image.new('RGB', size, 'white')
        page.paste(self.color, (0, 0, *size), ink)
        return page

    def save_png(self, dest):
        # Four samples per layout unit on each axis, A4 at 600 dpi.
        page = self.raster(tuple(v*4 for v in self.size))
        if self.paper is None and not self.transparent and self.color == '#000000':
            page = page.convert('1', dither=Image.Dither.NONE)
        page.save(dest, 'PNG', dpi=(600, 600))

    def draw_pdf(self, document, page_size):
        from reportlab.lib.utils import ImageReader
        from reportlab.lib.colors import HexColor
        if self.paper is not None and not self.preview_only:
            document.drawImage(ImageReader(self.paper), 0, 0, *page_size)
        if self.path.isEmpty():
            return
        document.saveState()
        document.translate(0, page_size[1])
        document.scale(page_size[0]/self.size[0], -page_size[1]/self.size[1])
        document.setFillColor(HexColor(self.color))
        path = document.beginPath()
        i = 0
        while i < self.path.elementCount():
            e = self.path.elementAt(i)
            if e.isMoveTo():
                path.moveTo(e.x, e.y)
            elif e.isCurveTo():
                b, c = self.path.elementAt(i+1), self.path.elementAt(i+2)
                path.curveTo(e.x, e.y, b.x, b.y, c.x, c.y)
                i += 2
            else:
                path.lineTo(e.x, e.y)
            i += 1
        document.drawPath(path, fill=1, stroke=0, fillMode=0)
        document.restoreState()
