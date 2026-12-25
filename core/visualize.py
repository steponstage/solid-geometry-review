"""Plotly rendering for the cube, the cutting plane and the section."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .geometry import (
    Section,
    cube_edges,
    cube_faces,
    cube_vertices,
    plane_basis,
)

CUBE_COLOR = "#8ea9ff"
EDGE_COLOR = "#25355f"
PLANE_COLOR = "#f59e0b"
SECTION_COLOR = "#f05252"
SECTION_LINE = "#b91c1c"


def _cube_triangles() -> tuple[list[int], list[int], list[int]]:
    vertices = cube_vertices()
    i_values: list[int] = []
    j_values: list[int] = []
    k_values: list[int] = []

    for face in cube_faces():
        a, b, c, d = face
        for triangle in ((a, b, c), (a, c, d)):
            p0, p1, p2 = vertices[list(triangle)]
            normal = np.cross(p1 - p0, p2 - p0)
            if np.dot(normal, (p0 + p1 + p2) / 3.0) < 0:
                triangle = (triangle[0], triangle[2], triangle[1])
            i_values.append(int(triangle[0]))
            j_values.append(int(triangle[1]))
            k_values.append(int(triangle[2]))

    return i_values, j_values, k_values


def _plane_patch(section: Section) -> np.ndarray:
    normal = np.asarray(section.normal, dtype=float)
    u, v = plane_basis(normal)

    if section.points:
        points = np.asarray(section.points, dtype=float)
        center = points.mean(axis=0)
        u_coords = (points - center) @ u
        v_coords = (points - center) @ v
        half_u = max(float(np.max(np.abs(u_coords))) + 0.35, 0.55)
        half_v = max(float(np.max(np.abs(v_coords))) + 0.35, 0.55)
    else:
        center = normal * section.offset
        half_u = half_v = 1.3

    corners = np.array(
        [
            center - u * half_u - v * half_v,
            center + u * half_u - v * half_v,
            center + u * half_u + v * half_v,
            center - u * half_u + v * half_v,
        ],
        dtype=float,
    )
    return corners


def build_figure(
    section: Section,
    *,
    show_section: bool = True,
    show_plane: bool = True,
    uirevision: str | None = None,
    height: int = 560,
) -> go.Figure:
    """Build the 3-D figure shown in the Streamlit app."""

    figure = go.Figure()
    vertices = cube_vertices()

    i_values, j_values, k_values = _cube_triangles()
    figure.add_trace(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=i_values,
            j=j_values,
            k=k_values,
            color=CUBE_COLOR,
            opacity=0.12,
            flatshading=True,
            lighting=dict(ambient=0.85, diffuse=0.35, specular=0.1, roughness=0.9),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_z: list[float | None] = []
    for first, second in cube_edges():
        edge_x.extend([float(vertices[first, 0]), float(vertices[second, 0]), None])
        edge_y.extend([float(vertices[first, 1]), float(vertices[second, 1]), None])
        edge_z.extend([float(vertices[first, 2]), float(vertices[second, 2]), None])
    figure.add_trace(
        go.Scatter3d(
            x=edge_x,
            y=edge_y,
            z=edge_z,
            mode="lines",
            line=dict(color=EDGE_COLOR, width=5),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    if show_plane:
        corners = _plane_patch(section)
        figure.add_trace(
            go.Mesh3d(
                x=corners[:, 0],
                y=corners[:, 1],
                z=corners[:, 2],
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color=PLANE_COLOR,
                opacity=0.18,
                flatshading=True,
                name="切割平面",
                showlegend=True,
                hoverinfo="skip",
            )
        )

    if show_section and section.points:
        points = np.asarray(section.points, dtype=float)
        count = len(points)
        if count >= 3:
            figure.add_trace(
                go.Mesh3d(
                    x=points[:, 0],
                    y=points[:, 1],
                    z=points[:, 2],
                    i=[0] * (count - 2),
                    j=list(range(1, count - 1)),
                    k=list(range(2, count)),
                    color=SECTION_COLOR,
                    opacity=0.78,
                    flatshading=True,
                    name="截面",
                    showlegend=True,
                    hoverinfo="skip",
                )
            )

            closed = np.vstack([points, points[0]])
            figure.add_trace(
                go.Scatter3d(
                    x=closed[:, 0],
                    y=closed[:, 1],
                    z=closed[:, 2],
                    mode="lines",
                    line=dict(color=SECTION_LINE, width=7),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        figure.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker=dict(size=4, color=SECTION_LINE),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    figure.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.0,
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12),
        ),
        scene=dict(
            xaxis=dict(visible=False, range=[-1.9, 1.9]),
            yaxis=dict(visible=False, range=[-1.9, 1.9]),
            zaxis=dict(visible=False, range=[-1.9, 1.9]),
            aspectmode="cube",
            dragmode="orbit",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
            bgcolor="rgba(0,0,0,0)",
        ),
        uirevision=uirevision,
    )
    return figure
