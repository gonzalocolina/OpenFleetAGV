"""Compiled face rasteriser of `render.Renderer` (optional, see `openfleet.common.jit`).

`fill_convex` is a line-by-line port of OpenCV's ``cv::fillConvexPoly`` for what the
renderer uses (one-channel 8-bit mask, ``LINE_8``, fixed-point vertices with ``shift``
fractional bits): the edge walk of ``FillConvexPoly``, the outline drawn by ``Line2`` and
its ``clipLine``. `raster_faces` runs the renderer's whole per-face loop (fill the face's
mask, then the inverse-depth test) in one call.

OpenCV may change its rasteriser between versions, so the port is compared with
``cv2.fillConvexPoly`` on thousands of random polygons when it loads (`_probe`) and the
renderer keeps calling OpenCV if a single pixel differs.
"""

from __future__ import annotations

import cv2
import numpy as np

from openfleet.common.jit import fma, kernel, verified

XY_SHIFT = 16
XY_ONE = 1 << XY_SHIFT


@kernel
def _tdiv(a, b):  # pragma: no cover - compiled
    """C integer division (truncates toward zero)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


@kernel
def _clip_line(width, height, x1, y1, x2, y2):  # pragma: no cover - compiled
    """cv::clipLine(Size2l, Point2l&, Point2l&): (inside, x1, y1, x2, y2)."""
    right, bottom = width - 1, height - 1
    if width <= 0 or height <= 0:
        return False, x1, y1, x2, y2
    c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8
    c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8
    if (c1 & c2) == 0 and (c1 | c2) != 0:
        if c1 & 12:
            a = 0 if c1 < 8 else bottom
            x1 += np.int64(float(a - y1) * float(x2 - x1) / float(y2 - y1))
            y1 = a
            c1 = (x1 < 0) + (x1 > right) * 2
        if c2 & 12:
            a = 0 if c2 < 8 else bottom
            x2 += np.int64(float(a - y2) * float(x2 - x1) / float(y2 - y1))
            y2 = a
            c2 = (x2 < 0) + (x2 > right) * 2
        if (c1 & c2) == 0 and (c1 | c2) != 0:
            if c1:
                a = 0 if c1 == 1 else right
                y1 += np.int64(float(a - x1) * float(y2 - y1) / float(x2 - x1))
                x1 = a
                c1 = 0
            if c2:
                a = 0 if c2 == 1 else right
                y2 += np.int64(float(a - x2) * float(y2 - y1) / float(x2 - x1))
                x2 = a
                c2 = 0
    return (c1 | c2) == 0, x1, y1, x2, y2


@kernel
def _put(img, x, y, color):  # pragma: no cover - compiled
    if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
        img[y, x] = color


@kernel
def _line2(img, p1x, p1y, p2x, p2y, color):  # pragma: no cover - compiled
    """cv::Line2 for a one-channel image (end points in XY_SHIFT fixed point)."""
    h, w = img.shape
    ok, p1x, p1y, p2x, p2y = _clip_line(np.int64(w) << XY_SHIFT, np.int64(h) << XY_SHIFT, p1x, p1y, p2x, p2y)
    if not ok:
        return
    dx = p2x - p1x
    dy = p2y - p1y
    j = np.int64(-1) if dx < 0 else np.int64(0)
    ax = (dx ^ j) - j
    i = np.int64(-1) if dy < 0 else np.int64(0)
    ay = (dy ^ i) - i
    if ax > ay:
        dy = (dy ^ j) - j
        if j:
            p1x, p2x = p2x, p1x
            p1y, p2y = p2y, p1y
        x_step = np.int64(XY_ONE)
        y_step = _tdiv(dy * (1 << XY_SHIFT), ax | 1)
        ecount = (p2x - p1x) >> XY_SHIFT
    else:
        dx = (dx ^ i) - i
        if i:
            p1x, p2x = p2x, p1x
            p1y, p2y = p2y, p1y
        x_step = _tdiv(dx * (1 << XY_SHIFT), ay | 1)
        y_step = np.int64(XY_ONE)
        ecount = (p2y - p1y) >> XY_SHIFT
    p1x += XY_ONE >> 1
    p1y += XY_ONE >> 1
    _put(img, (p2x + (XY_ONE >> 1)) >> XY_SHIFT, (p2y + (XY_ONE >> 1)) >> XY_SHIFT, color)
    if ax > ay:
        p1x >>= XY_SHIFT
        while ecount >= 0:
            _put(img, p1x, p1y >> XY_SHIFT, color)
            p1x += 1
            p1y += y_step
            ecount -= 1
    else:
        p1y >>= XY_SHIFT
        while ecount >= 0:
            _put(img, p1x >> XY_SHIFT, p1y, color)
            p1x += x_step
            p1y += 1
            ecount -= 1


@kernel
def fill_convex(img, v, npts, shift, color):  # pragma: no cover - compiled
    """cv::fillConvexPoly(img, v[:npts], color, LINE_8, shift) for a uint8 one-channel img.

    Only for shift >= 1: with shift == 0 OpenCV outlines the polygon with another routine
    (`Line`, not ported)."""
    h, w = img.shape
    delta = (1 << shift) >> 1
    delta1 = delta2 = XY_ONE >> 1  # LINE_8
    up = XY_SHIFT - shift
    p0x = np.int64(v[npts - 1, 0]) << up
    p0y = np.int64(v[npts - 1, 1]) << up
    xmin = xmax = np.int64(v[0, 0])
    ymin = ymax = np.int64(v[0, 1])
    imin = 0
    for i in range(npts):
        px, py = np.int64(v[i, 0]), np.int64(v[i, 1])
        if py < ymin:
            ymin = py
            imin = i
        ymax = max(ymax, py)
        xmax = max(xmax, px)
        xmin = min(xmin, px)
        px <<= up
        py <<= up
        _line2(img, p0x, p0y, px, py, color)
        p0x, p0y = px, py
    xmin = (xmin + delta) >> shift
    xmax = (xmax + delta) >> shift
    ymin = (ymin + delta) >> shift
    ymax = (ymax + delta) >> shift
    if npts < 3 or xmax < 0 or ymax < 0 or xmin >= w or ymin >= h:
        return
    ymax = min(ymax, h - 1)
    e_idx = np.array([imin, imin])
    e_di = np.array([1, npts - 1])
    e_x = np.array([-XY_ONE, -XY_ONE], np.int64)
    e_dx = np.zeros(2, np.int64)
    y = ymin
    e_ye = np.array([y, y], np.int64)
    edges = npts
    while True:
        for i in range(2):
            if y >= e_ye[i]:
                idx0 = e_idx[i]
                di = e_di[i]
                idx = idx0 + di
                if idx >= npts:
                    idx -= npts
                while True:
                    old = edges
                    edges -= 1  # `for (; edges-- > 0; )`: decrements on every test
                    if old <= 0:
                        break
                    ty = (np.int64(v[idx, 1]) + delta) >> shift
                    if ty > y:
                        xs = np.int64(v[idx0, 0])
                        xe = np.int64(v[idx, 0])
                        if shift != XY_SHIFT:
                            xs <<= up
                            xe <<= up
                        e_ye[i] = ty
                        e_dx[i] = _tdiv((xe - xs) * 2 + (ty - y), 2 * (ty - y))
                        e_x[i] = xs
                        e_idx[i] = idx
                        break
                    idx0 = idx
                    idx += di
                    if idx >= npts:
                        idx -= npts
        if edges < 0:
            break
        if y >= 0:
            left, right = (1, 0) if e_x[0] > e_x[1] else (0, 1)
            xx1 = (e_x[left] + delta1) >> XY_SHIFT
            xx2 = (e_x[right] + delta2) >> XY_SHIFT
            if xx2 >= 0 and xx1 < w:
                if xx1 < 0:
                    xx1 = 0
                if xx2 >= w:
                    xx2 = w - 1
                for x in range(xx1, xx2 + 1):
                    img[y, x] = color
        e_x[0] += e_dx[0]
        e_x[1] += e_dx[1]
        y += 1
        if y > ymax:
            break


@kernel
def _raster_faces(
    verts, nverts, boxes, faces, pa, pb, pc, shift, zinv, face_buf, mask_buf
):  # pragma: no cover
    """The per-face loop of `Renderer.render`: fill each face's mask in its box, then keep
    the pixels where its inverse depth pa*u + (pb*v + pc) is the largest so far."""
    for j in range(faces.shape[0]):
        u0, v0, u1, v1 = boxes[j, 0], boxes[j, 1], boxes[j, 2], boxes[j, 3]
        if u0 >= u1 or v0 >= v1:
            continue
        mask = mask_buf[v0:v1, u0:u1]
        mask[:, :] = 0
        fill_convex(mask, verts[j], nverts[j], shift, 1)
        k = faces[j]
        a, b, c = pa[k], pb[k], pc[k]
        for y in range(v1 - v0):
            row = b * float(v0 + y) + c
            for x in range(u1 - u0):
                if mask[y, x]:
                    d = a * float(u0 + x) + row
                    if d > zinv[v0 + y, u0 + x]:
                        zinv[v0 + y, u0 + x] = d
                        face_buf[v0 + y, u0 + x] = k + 1


@kernel
def _compose(img, ids, face_buf, face_colors, owner):  # pragma: no cover - compiled
    """img[drawn] = face_colors[face_buf - 1]; ids[drawn] = owner[face_buf - 1] where drawn."""
    for y in range(face_buf.shape[0]):
        for x in range(face_buf.shape[1]):
            f = face_buf[y, x]
            if f > 0:
                for ch in range(img.shape[2]):
                    img[y, x, ch] = face_colors[f - 1, ch]
                ids[y, x] = owner[f - 1]


@kernel
def _to_camera(verts, centre, rot):  # pragma: no cover - compiled
    """(verts - centre) @ rot.T for (F,4,3) vertices, rounded like OpenBLAS's FMA dgemm."""
    out = np.empty(verts.shape)
    for f in range(verts.shape[0]):
        for c in range(verts.shape[1]):
            a0 = verts[f, c, 0] - centre[0]
            a1 = verts[f, c, 1] - centre[1]
            a2 = verts[f, c, 2] - centre[2]
            for j in range(3):
                out[f, c, j] = fma(a2, rot[j, 2], fma(a1, rot[j, 1], a0 * rot[j, 0]))
    return out


def _probe_camera(fn) -> bool:
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 7, 64, 500, 3000):
        for _ in range(5):
            verts = rng.uniform(-30, 30, (n, 4, 3))
            centre = rng.uniform(-30, 30, 3)
            rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            if not np.array_equal(fn(verts, centre, rot), (verts - centre) @ rot.T):
                return False
    return True


to_camera = verified(_to_camera, _probe_camera, "camera transform")


def _probe(fn) -> bool:
    """`fill_convex` paints exactly the pixels cv2.fillConvexPoly paints."""
    rng = np.random.default_rng(0)
    for trial in range(3000):
        h, w = int(rng.integers(1, 40)), int(rng.integers(1, 40))
        n = int(rng.integers(3, 7))
        # random convex polygon (sorted angles around a centre), partly outside at times
        c = rng.uniform(-10, 50, 2)
        ang = np.sort(rng.uniform(0, 2 * np.pi, n))
        rad = rng.uniform(0.0, 25.0) * rng.uniform(0.5, 1.0, n)
        pts = np.stack([c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)], 1)
        if trial % 5 == 0:
            pts = np.round(pts)  # vertices on the pixel grid, degenerate edges
        shift = 4 if trial % 7 else int(rng.integers(1, 9))
        v = np.rint(pts * (1 << shift)).astype(np.int32)
        ref = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(ref, v, 1, cv2.LINE_8, shift)
        out = np.zeros((h, w), np.uint8)
        fn(out, v, n, shift, 1)
        if not np.array_equal(ref, out):
            return False
    return True


fill_convex_checked = verified(fill_convex, _probe, "fillConvexPoly")
raster_faces = _raster_faces if fill_convex_checked is not None else None
compose = _compose if raster_faces is not None else None
