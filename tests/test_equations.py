import math

import numpy as np
import pytest

from core.equations import (
    EquationInputError,
    EquationPlotError,
    analyze_equation,
    parse_equation,
)


def test_parse_accepts_common_syntax():
    expression = parse_equation("x^2 + y^2 + z^2 = 4")
    assert expression == parse_equation("x**2 + y**2 + z**2 = 4")


def test_parse_supports_implicit_multiplication():
    expression = parse_equation("2x - y + z = 3")
    assert str(expression) == "2*x - y + z - 3"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x^2 + y^2 + z^2",
        "x = 1 = 2",
        "a*x = 1",
        "x.__class__ = 1",
        "x**2 + y**2 = 4; import os",
    ],
)
def test_parse_rejects_invalid_or_unsupported_input(text):
    with pytest.raises(EquationInputError):
        parse_equation(text)


def test_sphere_analysis():
    result = analyze_equation("x**2 + y**2 + z**2 = 4", bound=4.0, resolution=25)
    assert result.sphere is not None
    assert result.sphere.radius == pytest.approx(2.0)
    assert result.sphere.center == (0.0, 0.0, 0.0)
    assert len(result.meshes) == 2
    for mesh in result.meshes:
        assert mesh.vertices.shape[1] == 3
        assert mesh.triangles.ndim == 2 and mesh.triangles.shape[1] == 3
        assert np.isfinite(mesh.vertices).all()
        assert np.abs(mesh.vertices).max() <= 4.0 + 1e-7
        assert np.issubdtype(mesh.triangles.dtype, np.integer)
        assert mesh.triangles.max() < len(mesh.vertices)


def test_shifted_sphere_center_and_radius():
    result = analyze_equation(
        "(x - 1)^2 + (y + 1)^2 + z^2 = 9",
        bound=6.0,
        resolution=21,
    )
    assert result.sphere is not None
    assert result.sphere.center == pytest.approx((1.0, -1.0, 0.0))
    assert result.sphere.radius == pytest.approx(3.0)


def test_paraboloid_is_an_explicit_surface():
    result = analyze_equation("z = x**2 + y**2", bound=4.0, resolution=25)
    assert result.sphere is None
    assert len(result.meshes) == 1
    assert "z = f(x, y)" in result.summary
    vertices = result.meshes[0].vertices
    assert vertices[:, 2].min() == pytest.approx(0.0, abs=1e-6)
    assert vertices[:, 2].max() <= 4.0 + 1e-7


def test_cylinder_solved_for_y():
    result = analyze_equation("x**2 + y**2 = 4", bound=3.0, resolution=21)
    assert len(result.meshes) == 2
    assert "y = f(x, z)" in result.summary
    for mesh in result.meshes:
        radii = np.sqrt(mesh.vertices[:, 0] ** 2 + mesh.vertices[:, 1] ** 2)
        assert np.allclose(radii, 2.0, atol=1e-6)


def test_vertical_plane_solved_for_x():
    result = analyze_equation("x = 1", bound=3.0, resolution=15)
    assert "平面" in result.summary
    assert np.allclose(result.meshes[0].vertices[:, 0], 1.0)


def test_equation_without_real_points():
    with pytest.raises(EquationPlotError):
        analyze_equation("x**2 + y**2 + z**2 + 1 = 0", bound=4.0, resolution=15)


def test_sphere_radius_detection_with_linear_terms():
    result = analyze_equation(
        "x**2 + y**2 + z**2 - 2x + 4y = 0",
        bound=5.0,
        resolution=15,
    )
    assert result.sphere is not None
    assert result.sphere.center == pytest.approx((1.0, -2.0, 0.0))
    assert result.sphere.radius == pytest.approx(math.sqrt(5))
