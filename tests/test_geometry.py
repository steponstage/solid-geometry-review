import math

import numpy as np
import pytest

from core.geometry import (
    angles_t_from_equation,
    format_plane_equation,
    normal_from_angles,
    parse_point,
    plane_from_three_points,
    plane_basis,
    section_from_angles,
    support,
)
from core.presets import PRESETS, PRESETS_BY_ID


def section_for(preset_id: str):
    preset = PRESETS_BY_ID[preset_id]
    return section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)


def test_normal_has_unit_length():
    for theta, phi in [(0, 0), (54.7356, 45), (90, 45), (180, 123)]:
        assert np.isclose(np.linalg.norm(normal_from_angles(theta, phi)), 1.0)


def test_plane_basis_is_orthonormal():
    normal = normal_from_angles(54.7356, 45)
    u, v = plane_basis(normal)
    assert np.isclose(np.linalg.norm(u), 1.0)
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert np.isclose(np.dot(u, v), 0.0)
    assert np.isclose(np.dot(u, normal), 0.0)
    assert np.isclose(np.dot(v, normal), 0.0)


def test_equation_conversion():
    theta, phi, t = angles_t_from_equation(1, 1, 1, 0)
    assert math.isclose(theta, 54.735610317245346, rel_tol=1e-9)
    assert math.isclose(phi, 45.0, rel_tol=1e-9)
    assert math.isclose(t, 0.0, abs_tol=1e-12)

    theta, phi, t = angles_t_from_equation(1, 1, 3, 1.25)
    assert math.isclose(t, 0.25, rel_tol=1e-9)
    assert math.isclose(theta, 25.239401820678928, rel_tol=1e-9)


def test_hexagon_through_edge_midpoints():
    section = section_for("hexagon_mid")
    assert section.sides == 6
    assert section.shape_name == "正六边形"
    assert np.isclose(section.area, 3 * math.sqrt(3), atol=1e-7)


def test_equilateral_triangle_through_vertices():
    section = section_for("triangle_vertices")
    assert section.sides == 3
    assert section.shape_name == "等边三角形"
    assert np.isclose(section.area, 2 * math.sqrt(3), atol=1e-7)


def test_small_triangle_near_vertex():
    section = section_for("triangle_small")
    assert section.sides == 3
    assert section.shape_name == "等边三角形"
    assert np.isclose(section.area, math.sqrt(3) / 2, atol=1e-7)


def test_square_parallel_to_face():
    section = section_for("square_face")
    assert section.sides == 4
    assert section.shape_name == "正方形"
    assert np.isclose(section.area, 4.0, atol=1e-7)


def test_rectangle_containing_two_opposite_edges():
    section = section_for("rectangle_edges")
    assert section.sides == 4
    assert section.shape_name == "矩形"
    assert np.isclose(section.area, 4 * math.sqrt(2), atol=1e-7)


def test_pentagon():
    section = section_for("pentagon_faces")
    assert section.sides == 5
    assert section.shape_name == "五边形"
    assert section.area > 0


@pytest.mark.parametrize("preset", PRESETS)
def test_all_presets_are_well_formed(preset):
    section = section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)
    assert section.sides >= 3
    assert section.area > 0
    assert section.shape_name != "退化截面"
    assert np.isclose(
        support(normal_from_angles(preset.theta_deg, preset.phi_deg)),
        support(section.normal),
        atol=1e-9,
    )


def test_tangent_plane_is_degenerate():
    theta, phi, t = angles_t_from_equation(1, 1, 1, 3)
    section = section_from_angles(theta, phi, t)
    assert section.sides < 3
    assert section.area == 0.0


def test_plane_missing_cube():
    normal = normal_from_angles(90, 0)
    section = section_from_angles(90, 0, 1.2)
    assert section.sides == 0
    assert section.shape_name == "无截面"
    assert np.isclose(section.offset, 1.2 * support(normal))


def test_format_plane_equation():
    text = format_plane_equation([1, 0, 0], 0.5)
    assert text == "1.00x = 0.50"
    assert format_plane_equation([0, 0, 0.5], 0) == "0.50z = 0"


def test_parse_point_accepts_common_formats():
    assert np.allclose(parse_point("(1, -1, 0)"), [1, -1, 0])
    assert np.allclose(parse_point("1/2 0 -0.5"), [0.5, 0, -0.5])
    with pytest.raises(ValueError):
        parse_point("(1, 0)")
    with pytest.raises(ValueError):
        parse_point("1, abc, 0")


def test_plane_from_three_points_makes_hexagon_plane():
    plane = plane_from_three_points(
        (1, -1, 0),
        (1, 0, -1),
        (0, 1, -1),
    )
    section = section_from_angles(plane.theta_deg, plane.phi_deg, plane.t)
    assert plane.t == pytest.approx(0.0, abs=1e-9)
    assert section.sides == 6
    assert section.shape_name == "正六边形"


def test_plane_from_three_points_on_face():
    plane = plane_from_three_points((0, 0, 1), (1, 0, 1), (0, 1, 1))
    assert plane.t == pytest.approx(1.0)
    assert plane.theta_deg == pytest.approx(0.0)
    section = section_from_angles(plane.theta_deg, plane.phi_deg, plane.t)
    assert section.sides == 4
    assert section.shape_name == "正方形"


def test_plane_from_three_points_rejects_collinear_or_missing_plane():
    with pytest.raises(ValueError):
        plane_from_three_points((0, 0, 0), (1, 0, 0), (2, 0, 0))
    with pytest.raises(ValueError):
        plane_from_three_points((0, 0, 2), (1, 0, 2), (0, 1, 2))
