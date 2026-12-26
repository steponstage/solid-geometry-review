"""Exact geometry for slicing a cube with a plane.

Coordinate system
-----------------
The cube is centred at the origin, has side length 2, and is the set
``{x in [-1, 1]^3}``.  A plane is described by a *unit* normal ``n`` and an
offset ``d`` as ``n . x = d``.

For the UI we use two angles and a relative offset:

    n = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))
    support = |n_x| + |n_y| + |n_z|
    d = t * support

``t`` is in (-1, 1); t = 0 passes through the centre, and |t| close to 1
places the plane close to a vertex or an edge of the cube.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Sequence

import numpy as np

EPS = 1e-9
HULL_EPS = 1e-8


@dataclass(frozen=True)
class Section:
    """The polygon obtained by slicing the cube with a plane."""

    points: tuple[tuple[float, float, float], ...]
    sides: int
    shape_name: str
    area: float
    normal: tuple[float, float, float]
    offset: float
    t: float


@dataclass(frozen=True)
class PointPlane:
    """A plane derived from three user-entered points."""

    normal: tuple[float, float, float]
    offset: float
    theta_deg: float
    phi_deg: float
    t: float


def cube_vertices() -> np.ndarray:
    """Return the 8 vertices of the cube as an (8, 3) array."""

    return np.array(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=float)


def cube_edges() -> list[tuple[int, int]]:
    """Return the 12 edges as index pairs into :func:`cube_vertices`."""

    vertices = cube_vertices()
    edges: list[tuple[int, int]] = []
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            if np.count_nonzero(vertices[i] != vertices[j]) == 1:
                edges.append((i, j))
    return edges


def cube_faces() -> list[tuple[int, int, int, int]]:
    """Return the 6 faces as cyclic index quads (outward ordering is not assumed)."""

    return [
        (0, 1, 3, 2),  # x = -1
        (4, 5, 7, 6),  # x = +1
        (0, 1, 5, 4),  # y = -1
        (2, 3, 7, 6),  # y = +1
        (0, 2, 6, 4),  # z = -1
        (1, 3, 7, 5),  # z = +1
    ]


def normal_from_angles(theta_deg: float, phi_deg: float) -> np.ndarray:
    """Convert spherical angles (degrees) into a unit normal."""

    theta = math.radians(float(theta_deg))
    phi = math.radians(float(phi_deg))
    return np.array(
        [
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
            math.cos(theta),
        ],
        dtype=float,
    )


def support(normal: Sequence[float]) -> float:
    """Support function of the cube in the direction of ``normal``."""

    n = np.asarray(normal, dtype=float)
    return float(np.abs(n).sum())


def angles_from_normal(normal: Sequence[float]) -> tuple[float, float]:
    """Inverse of :func:`normal_from_angles` (returns degrees)."""

    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    theta = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
    if abs(n[0]) < 1e-12 and abs(n[1]) < 1e-12:
        phi = 0.0
    else:
        phi = math.degrees(math.atan2(n[1], n[0])) % 360.0
    return theta, phi


def parse_point(text: str) -> np.ndarray:
    """Parse a point such as ``(1, -1, 0)`` or ``1/2, 0, -1``."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("请输入一个三维点，例如 (1, 0, -1)。")
    cleaned = text.strip()
    for old, new in {
        "，": ",",
        "（": "(",
        "）": ")",
        "－": "-",
        "−": "-",
    }.items():
        cleaned = cleaned.replace(old, new)
    cleaned = cleaned.strip("()[]{} ")
    parts = [part for part in re.split(r"[,\s]+", cleaned) if part]
    if len(parts) != 3:
        raise ValueError("一个点需要三个坐标，例如 (1, 0, -1)。")
    coordinates: list[float] = []
    for part in parts:
        try:
            if "/" in part:
                coordinates.append(float(Fraction(part)))
            else:
                coordinates.append(float(part))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"无法识别坐标“{part}”。请使用数字，例如 1、0.5 或 1/2。") from exc
    return np.array(coordinates, dtype=float)


def plane_from_three_points(
    first: Sequence[float],
    second: Sequence[float],
    third: Sequence[float],
) -> PointPlane:
    """Return the plane through three non-collinear points.

    The normal is oriented so that the relative position ``t`` is non-negative;
    both choices describe the same plane.
    """

    points = [
        np.asarray(point, dtype=float).reshape(-1)
        for point in (first, second, third)
    ]
    if any(point.size != 3 for point in points):
        raise ValueError("每个点都必须包含 3 个坐标。")

    first_vector = points[1] - points[0]
    second_vector = points[2] - points[0]
    normal = np.cross(first_vector, second_vector)
    length = float(np.linalg.norm(normal))
    if length < 1e-9:
        raise ValueError("三点共线，无法确定一个平面。")
    normal = normal / length
    offset = float(np.dot(normal, points[0]))

    plane_support = support(normal)
    t = offset / plane_support if plane_support > 0 else 0.0
    if t < 0:
        normal = -normal
        offset = -offset
        t = -t
    if t > 1.0 + 1e-6:
        raise ValueError("这三个点确定的平面没有与正方体相交。")
    t = min(t, 1.0)

    theta, phi = angles_from_normal(normal)
    return PointPlane(
        normal=tuple(float(value) for value in normal),
        offset=float(offset),
        theta_deg=theta,
        phi_deg=phi,
        t=float(t),
    )


def angles_t_from_equation(
    a: float, b: float, c: float, d: float
) -> tuple[float, float, float]:
    """Convert ``a x + b y + c z = d`` into ``(theta, phi, t)``.

    ``d`` is in the same (unnormalised) units as ``a, b, c``.  The returned
    values are suitable for :func:`section_from_angles`.
    """

    raw = np.array([a, b, c], dtype=float)
    if np.linalg.norm(raw) < EPS:
        raise ValueError("The plane normal must be non-zero.")
    normal = raw / np.linalg.norm(raw)
    theta, phi = angles_from_normal(normal)
    t = float(d / (abs(a) + abs(b) + abs(c)))
    return theta, phi, t


def plane_basis(normal: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return an orthonormal basis (u, v) of the plane perpendicular to ``normal``."""

    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    reference = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, reference)
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    v = v / np.linalg.norm(v)
    return u, v


def _dedupe(points: Iterable[np.ndarray], tol: float = 1e-7) -> list[np.ndarray]:
    unique: list[np.ndarray] = []
    for point in points:
        if not any(np.linalg.norm(point - other) <= tol for other in unique):
            unique.append(np.asarray(point, dtype=float))
    return unique


def _collect_intersection_points(normal: np.ndarray, offset: float) -> list[np.ndarray]:
    """Collect all cube-edge points that lie on the plane."""

    vertices = cube_vertices()
    values = vertices @ normal - offset
    points: list[np.ndarray] = []

    for i, j in cube_edges():
        p, q = vertices[i], vertices[j]
        fp, fq = values[i], values[j]

        if abs(fp) <= EPS and abs(fq) <= EPS:
            # The plane contains the whole edge.
            points.extend((p, q))
        elif abs(fp) <= EPS:
            points.append(p)
        elif abs(fq) <= EPS:
            points.append(q)
        elif fp * fq < 0:
            ratio = -fp / (fq - fp)
            points.append(p + ratio * (q - p))

    return _dedupe(points)


def _hull_2d(points: Sequence[np.ndarray]) -> list[int]:
    """Indices of the convex hull of 2-D points, counter-clockwise.

    Points are given as a sequence of (x, y) arrays and the result is a list
    of indices into that sequence.  Duplicate points must already be removed.
    """

    count = len(points)
    if count <= 1:
        return list(range(count))

    order = sorted(range(count), key=lambda i: (points[i][0], points[i][1]))

    def cross(o: int, a: int, b: int) -> float:
        return (points[a][0] - points[o][0]) * (points[b][1] - points[o][1]) - (
            points[a][1] - points[o][1]
        ) * (points[b][0] - points[o][0])

    lower: list[int] = []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= HULL_EPS:
            lower.pop()
        lower.append(i)

    upper: list[int] = []
    for i in reversed(order):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= HULL_EPS:
            upper.pop()
        upper.append(i)

    hull = lower[:-1] + upper[:-1]
    return hull if hull else list(range(count))


def _side_lengths(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)


def _interior_angles(points: np.ndarray) -> np.ndarray:
    previous = np.roll(points, 1, axis=0)
    following = np.roll(points, -1, axis=0)
    first = previous - points
    second = following - points
    first = first / np.linalg.norm(first, axis=1, keepdims=True)
    second = second / np.linalg.norm(second, axis=1, keepdims=True)
    cosines = np.clip(np.sum(first * second, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cosines))


def _all_close(values: np.ndarray, target: float, tol: float = 1e-6) -> bool:
    return bool(np.allclose(values, target, atol=tol, rtol=tol))


def _name_shape(points: np.ndarray) -> str:
    sides = len(points)
    lengths = _side_lengths(points)
    angles = _interior_angles(points)

    if sides == 3:
        if _all_close(lengths, lengths[0]):
            return "等边三角形"
        sorted_lengths = np.sort(lengths)
        if abs(sorted_lengths[0] - sorted_lengths[1]) <= 1e-6 or abs(
            sorted_lengths[1] - sorted_lengths[2]
        ) <= 1e-6:
            return "等腰三角形"
        return "三角形"

    if sides == 4:
        right_angles = _all_close(angles, 90.0, tol=1e-5)
        equal_sides = _all_close(lengths, lengths[0])
        if right_angles:
            return "正方形" if equal_sides else "矩形"
        if equal_sides:
            return "菱形"
        if _opposite_sides_parallel(points):
            return "平行四边形"
        return "四边形"

    if sides == 5:
        return "五边形"

    if sides == 6:
        if _all_close(lengths, lengths[0]) and _all_close(angles, angles[0], tol=1e-5):
            return "正六边形"
        return "六边形"

    return f"{sides}边形"


def _opposite_sides_parallel(points: np.ndarray) -> bool:
    edges = np.roll(points, -1, axis=0) - points
    for first_index, second_index in ((0, 2), (1, 3)):
        first = edges[first_index]
        second = edges[second_index]
        if np.linalg.norm(np.cross(first, second)) > 1e-6:
            return False
    return True


def _build_section(normal: np.ndarray, offset: float, t: float) -> Section:
    points = _collect_intersection_points(normal, offset)

    if not points:
        return Section((), 0, "无截面", 0.0, tuple(normal), offset, t)
    if len(points) == 1:
        return Section((tuple(points[0]),), 1, "一个点", 0.0, tuple(normal), offset, t)

    u, v = plane_basis(normal)
    projected = np.array([[point @ u, point @ v] for point in points], dtype=float)

    if len(points) >= 3:
        hull = _hull_2d([projected[i] for i in range(len(projected))])
        hull_points_3d = np.array([points[i] for i in hull], dtype=float)
        hull_points_2d = projected[hull]
    else:
        hull_points_3d = np.array(points, dtype=float)
        hull_points_2d = projected

    # Never trust a polygon with fewer than three vertices.
    if len(hull_points_3d) < 3:
        if len(hull_points_3d) == 2:
            return Section(
                tuple(tuple(point) for point in hull_points_3d),
                2,
                "一条线段",
                0.0,
                tuple(normal),
                offset,
                t,
            )
        return Section((), 0, "无截面", 0.0, tuple(normal), offset, t)

    x = hull_points_2d[:, 0]
    y = hull_points_2d[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area <= 1e-10:
        return Section(
            tuple(tuple(point) for point in hull_points_3d),
            len(hull_points_3d),
            "退化截面",
            0.0,
            tuple(normal),
            offset,
            t,
        )

    return Section(
        points=tuple(tuple(float(value) for value in point) for point in hull_points_3d),
        sides=len(hull_points_3d),
        shape_name=_name_shape(hull_points_3d),
        area=area,
        normal=tuple(float(value) for value in normal),
        offset=float(offset),
        t=float(t),
    )


def section_from_angles(theta_deg: float, phi_deg: float, t: float) -> Section:
    """Slice the cube with the plane described by the UI's ``(theta, phi, t)``."""

    normal = normal_from_angles(theta_deg, phi_deg)
    offset = float(t) * support(normal)
    return _build_section(normal, offset, float(t))


def format_plane_equation(
    normal: Sequence[float], offset: float, digits: int = 2
) -> str:
    """Format ``n . x = d`` in a compact human-readable form."""

    coefficients = [float(value) for value in normal]
    smooth = [0.0 if abs(value) < 0.5 * 10 ** (-digits) else value for value in coefficients]
    terms: list[str] = []
    names = ("x", "y", "z")

    for coefficient, name in zip(smooth, names):
        if abs(coefficient) < 0.5 * 10 ** (-digits):
            continue
        magnitude = abs(coefficient)
        if not terms:
            terms.append(("-" if coefficient < 0 else "") + f"{magnitude:.{digits}f}{name}")
        else:
            terms.append((" - " if coefficient < 0 else " + ") + f"{magnitude:.{digits}f}{name}")

    left = "".join(terms) if terms else "0"
    if abs(offset) < 0.5 * 10 ** (-digits):
        right = "0"
    else:
        right = f"{offset:.{digits}f}"
    return f"{left} = {right}"
