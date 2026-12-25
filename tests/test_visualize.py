from core.geometry import section_from_angles
from core.equations import analyze_equation
from core.presets import PRESETS_BY_ID
from core.visualize import build_equation_figure, build_figure


def test_figure_contains_cube_plane_and_section():
    preset = PRESETS_BY_ID["hexagon_mid"]
    section = section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)

    figure = build_figure(section, uirevision="test")
    names = [trace.name for trace in figure.data if getattr(trace, "name", None)]
    assert "切割平面" in names
    assert "截面" in names
    assert len(figure.data) == 6
    assert figure.layout.height == 560


def test_hidden_section_removes_section_traces():
    preset = PRESETS_BY_ID["pentagon_faces"]
    section = section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)

    figure = build_figure(section, show_section=False)
    names = [trace.name for trace in figure.data if getattr(trace, "name", None)]
    assert "截面" not in names
    assert len(figure.data) == 3


def test_axes_can_be_shown_on_cube_figure():
    preset = PRESETS_BY_ID["hexagon_mid"]
    section = section_from_angles(preset.theta_deg, preset.phi_deg, preset.t)
    figure = build_figure(section, show_axes=True)
    assert figure.layout.scene.xaxis.visible is True
    assert figure.layout.scene.yaxis.title.text == "y"


def test_equation_figure_has_two_surfaces_and_sphere_center():
    sphere = analyze_equation("x**2 + y**2 + z**2 = 4", bound=4.0, resolution=15)
    paraboloid = analyze_equation("z = x**2 + y**2", bound=4.0, resolution=15)
    figure = build_equation_figure(
        [sphere, paraboloid],
        labels=["球面", "抛物面"],
        bound=4.0,
    )
    names = [trace.name for trace in figure.data]
    assert names.count("球面") == 2
    assert "抛物面" in names
    assert "球心" in names
    assert figure.layout.scene.xaxis.visible is True
    assert figure.layout.scene.xaxis.range == (-4.0, 4.0)
