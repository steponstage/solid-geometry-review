"""Parse equations and turn them into meshes for 3-D plotting.

The plotter supports equations that can be solved explicitly for one of
``x``, ``y`` or ``z``.  For example, both surfaces below become two
hemispheres / one paraboloid:

    x**2 + y**2 + z**2 = 4
    z = x**2 + y**2

The input is deliberately restricted to a small mathematical language: no
attribute access, no arbitrary names, and only the listed elementary
functions.  This keeps the public Streamlit app from evaluating arbitrary
Python.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

x, y, z = sp.symbols("x y z")

MAX_INPUT_CHARS = 300


class EquationInputError(ValueError):
    """The user-entered equation cannot be parsed."""


class EquationPlotError(ValueError):
    """The equation is valid but no real surface can be drawn in the range."""


@dataclass(frozen=True)
class SphereInfo:
    center: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class SurfaceMesh:
    vertices: np.ndarray
    triangles: np.ndarray


@dataclass(frozen=True)
class EquationResult:
    source: str
    summary: str
    meshes: tuple[SurfaceMesh, ...]
    sphere: SphereInfo | None = None


_ALLOWED_FUNCTIONS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
}

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)
_GLOBAL_DICT = {
    "__builtins__": {},
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
    "Function": sp.Function,
    **_ALLOWED_FUNCTIONS,
}
_ALLOWED_NAMES = {"x", "y", "z", *_ALLOWED_FUNCTIONS}

_SUPERSCRIPTS = {
    "⁰": "**0",
    "¹": "**1",
    "²": "**2",
    "³": "**3",
    "⁴": "**4",
    "⁵": "**5",
    "⁶": "**6",
    "⁷": "**7",
    "⁸": "**8",
    "⁹": "**9",
}


def parse_equation(text: str) -> sp.Expr:
    """Parse ``left = right`` into the SymPy expression ``left - right``."""

    if not isinstance(text, str) or not text.strip():
        raise EquationInputError("请输入一个方程，例如 x**2 + y**2 + z**2 = 4。")
    if len(text) > MAX_INPUT_CHARS:
        raise EquationInputError(f"方程太长了，最多支持 {MAX_INPUT_CHARS} 个字符。")

    source = text.strip()
    normalized = source
    for old, new in {
        "＝": "=",
        "＋": "+",
        "－": "-",
        "−": "-",
        "×": "*",
        "÷": "/",
        "（": "(",
        "）": ")",
        "π": "pi",
    }.items():
        normalized = normalized.replace(old, new)
    for superscript, replacement in _SUPERSCRIPTS.items():
        normalized = normalized.replace(superscript, replacement)
    normalized = normalized.replace("^", "**").strip()

    if normalized.count("=") != 1:
        raise EquationInputError(
            "请使用一个等号写成方程，例如 x**2 + y**2 + z**2 = 4。"
        )
    if not re.fullmatch(r"[0-9A-Za-z+\-*/().\s=]+", normalized):
        raise EquationInputError("方程里有不支持的字符。请只使用数字、x/y/z、运算符和内置函数。")

    for name in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", normalized):
        if name not in _ALLOWED_NAMES:
            raise EquationInputError(
                f"不支持的符号“{name}”。目前只支持 x、y、z 和常见初等函数。"
            )

    lhs_text, rhs_text = normalized.split("=", 1)
    if not lhs_text.strip() or not rhs_text.strip():
        raise EquationInputError("等号两边都需要有内容。")

    local_dict = {"x": x, "y": y, "z": z}
    try:
        lhs = parse_expr(
            lhs_text,
            local_dict=local_dict,
            global_dict=_GLOBAL_DICT,
            transformations=_TRANSFORMATIONS,
        )
        rhs = parse_expr(
            rhs_text,
            local_dict=local_dict,
            global_dict=_GLOBAL_DICT,
            transformations=_TRANSFORMATIONS,
        )
    except Exception as exc:  # SymPy raises several exception types
        raise EquationInputError(f"方程解析失败：{exc}") from exc

    expression = sp.simplify(lhs - rhs)
    unknown = expression.free_symbols - {x, y, z}
    if unknown:
        raise EquationInputError("目前只支持含 x、y、z 的方程。")
    if expression == 0:
        raise EquationInputError("这是一个恒等式，不能表示一个曲面。")
    return expression


def _sphere_info(expression: sp.Expr) -> SphereInfo | None:
    try:
        poly = sp.Poly(expression, x, y, z)
    except sp.PolynomialError:
        return None
    if poly.total_degree() > 2:
        return None

    a = poly.coeff_monomial(x**2)
    b = poly.coeff_monomial(y**2)
    c = poly.coeff_monomial(z**2)
    if a == 0 or sp.simplify(a - b) != 0 or sp.simplify(a - c) != 0:
        return None
    for term in (x * y, x * z, y * z):
        if poly.coeff_monomial(term) != 0:
            return None

    d = poly.coeff_monomial(x)
    e = poly.coeff_monomial(y)
    f = poly.coeff_monomial(z)
    constant = poly.coeff_monomial(1)
    center = (-d / (2 * a), -e / (2 * a), -f / (2 * a))
    radius_sq = sp.simplify(
        center[0] ** 2 + center[1] ** 2 + center[2] ** 2 - constant / a
    )
    try:
        center_values = tuple(float(sp.N(value)) for value in center)
        radius_squared = float(sp.N(radius_sq))
    except (TypeError, ValueError):
        return None
    if radius_squared < 0:
        return None
    return SphereInfo(center=center_values, radius=math.sqrt(max(radius_squared, 0.0)))


def _is_plane(expression: sp.Expr) -> bool:
    try:
        poly = sp.Poly(expression, x, y, z)
    except sp.PolynomialError:
        return False
    return poly.total_degree() == 1


def _build_mesh(
    solution: sp.Expr,
    dependent: str,
    bound: float,
    resolution: int,
) -> SurfaceMesh | None:
    if dependent == "z":
        free_variables = (x, y)
    elif dependent == "y":
        free_variables = (x, z)
    else:
        free_variables = (y, z)

    try:
        function = sp.lambdify(free_variables, solution, modules=["numpy"])
    except Exception:
        return None

    base = np.linspace(-bound, bound, resolution)
    u, v = np.meshgrid(base, base, indexing="ij")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            values = np.asarray(function(u, v))
        except Exception:
            return None

    if values.ndim == 0:
        values = np.full(u.shape, values.item())
    elif values.shape != u.shape:
        try:
            values = np.broadcast_to(values, u.shape)
        except ValueError:
            return None

    if np.iscomplexobj(values):
        real_values = values.real
        valid = np.isfinite(real_values) & (np.abs(values.imag) < 1e-8)
        values = real_values
    else:
        try:
            values = values.astype(float)
        except (TypeError, ValueError):
            return None
        valid = np.isfinite(values)

    valid &= np.abs(values) <= bound + 1e-9

    if dependent == "z":
        coordinates = np.stack([u, v, values], axis=-1)
    elif dependent == "y":
        coordinates = np.stack([u, values, v], axis=-1)
    else:
        coordinates = np.stack([values, u, v], axis=-1)

    if not valid.any():
        return None

    valid_flat = valid.ravel()
    n_u, n_v = valid.shape
    triangle_indices: list[tuple[int, int, int]] = []
    for i in range(n_u - 1):
        row = i * n_v
        next_row = (i + 1) * n_v
        for j in range(n_v - 1):
            a = row + j
            b = next_row + j
            c = row + j + 1
            d = next_row + j + 1
            if valid_flat[a] and valid_flat[b] and valid_flat[c]:
                triangle_indices.append((a, b, c))
            if valid_flat[b] and valid_flat[d] and valid_flat[c]:
                triangle_indices.append((b, d, c))

    if not triangle_indices:
        return None

    used = np.unique(np.asarray(triangle_indices, dtype=int).ravel())
    remap = -np.ones(valid_flat.size, dtype=int)
    remap[used] = np.arange(len(used))
    vertices = coordinates.reshape(-1, 3)[used]
    triangles = remap[np.asarray(triangle_indices, dtype=int)]
    return SurfaceMesh(vertices=vertices, triangles=triangles)


def _solve_for(expression: sp.Expr, variable: sp.Symbol) -> list[sp.Expr]:
    try:
        solutions = sp.solve(expression, variable)
    except Exception:
        return []
    if not isinstance(solutions, list):
        return []
    return [solution for solution in solutions if isinstance(solution, sp.Expr)]


def analyze_equation(text: str, bound: float = 4.0, resolution: int = 45) -> EquationResult:
    """Parse an equation and produce meshes inside ``[-bound, bound]^3``."""

    if bound <= 0:
        raise EquationPlotError("显示范围必须大于 0。")
    if resolution < 8:
        resolution = 8
    if resolution > 90:
        resolution = 90

    expression = parse_equation(text)
    sphere = _sphere_info(expression)
    plane = _is_plane(expression)

    meshes: list[SurfaceMesh] = []
    dependent_axis: str | None = None
    for axis, variable in (("z", z), ("y", y), ("x", x)):
        solutions = _solve_for(expression, variable)
        if not solutions:
            continue
        for solution in solutions:
            mesh = _build_mesh(solution, axis, bound, resolution)
            if mesh is not None:
                meshes.append(mesh)
        if meshes:
            dependent_axis = axis
            break

    if not meshes:
        raise EquationPlotError(
            "在给定范围内没有找到实数曲面。请检查方程，或尝试增大显示范围。"
        )

    branch_count = len(meshes)
    if sphere is not None:
        center_text = ", ".join(f"{value:.2f}" for value in sphere.center)
        summary = (
            f"球面：球心 ({center_text})，半径约 {sphere.radius:.2f}，"
            f"共 {branch_count} 个曲面片。"
        )
    elif plane:
        summary = f"平面，共 {branch_count} 个曲面片。"
    elif dependent_axis == "z":
        summary = f"已按 z = f(x, y) 绘制，共 {branch_count} 个曲面片。"
    elif dependent_axis == "y":
        summary = f"已按 y = f(x, z) 绘制，共 {branch_count} 个曲面片。"
    else:
        summary = f"已按 x = f(y, z) 绘制，共 {branch_count} 个曲面片。"

    return EquationResult(source=text.strip(), summary=summary, meshes=tuple(meshes), sphere=sphere)
