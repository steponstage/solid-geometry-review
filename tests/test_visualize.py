from core.geometry import section_from_angles
from core.presets import PRESETS_BY_ID
from core.visualize import build_figure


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
