"""Curated cube-section presets used for exploration and the quiz."""

from __future__ import annotations

from dataclasses import dataclass

from .geometry import angles_t_from_equation


@dataclass(frozen=True)
class Preset:
    """A named plane configuration.

    ``theta_deg``, ``phi_deg`` and ``t`` are derived from the displayed
    equation so that the UI's continuous controls can reproduce it exactly.
    """

    id: str
    label: str
    note: str
    equation: str
    theta_deg: float
    phi_deg: float
    t: float
    quiz: bool = True


def _make_preset(
    preset_id: str,
    label: str,
    note: str,
    equation: str,
    coefficients: tuple[float, float, float, float],
    quiz: bool = True,
) -> Preset:
    theta, phi, t = angles_t_from_equation(*coefficients)
    return Preset(
        id=preset_id,
        label=label,
        note=note,
        equation=equation,
        theta_deg=theta,
        phi_deg=phi,
        t=t,
        quiz=quiz,
    )


PRESETS: tuple[Preset, ...] = (
    _make_preset(
        "hexagon_mid",
        "正六边形",
        "平面过六条棱的中点",
        "x + y + z = 0",
        (1, 1, 1, 0),
    ),
    _make_preset(
        "triangle_vertices",
        "等边三角形",
        "平面过三个顶点",
        "x + y + z = 1",
        (1, 1, 1, 1),
    ),
    _make_preset(
        "square_face",
        "正方形",
        "平面平行于侧面",
        "x = 1/2",
        (1, 0, 0, 0.5),
    ),
    _make_preset(
        "rectangle_edges",
        "矩形",
        "平面过两条相对棱",
        "x + y = 0",
        (1, 1, 0, 0),
    ),
    _make_preset(
        "pentagon_faces",
        "五边形",
        "平面与五个面相交",
        "x + y + 3z = 5/4",
        (1, 1, 3, 1.25),
    ),
    _make_preset(
        "triangle_small",
        "小三角形",
        "平面靠近一个顶点",
        "x + y + z = 2",
        (1, 1, 1, 2),
    ),
)

PRESETS_BY_ID: dict[str, Preset] = {preset.id: preset for preset in PRESETS}
DEFAULT_PRESET_ID = "hexagon_mid"
QUIZ_PRESETS: tuple[Preset, ...] = tuple(preset for preset in PRESETS if preset.quiz)
