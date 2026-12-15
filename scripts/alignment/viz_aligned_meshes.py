"""Write an offline HTML overlay for two meshes in the same pot coordinates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
import plotly.graph_objects as go


def mesh_trace(path: Path, label: str, color: str, max_faces: int):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or len(mesh.triangles) == 0:
        raise ValueError(f"mesh has no triangles: {path}")
    if len(mesh.triangles) > max_faces:
        mesh = mesh.simplify_quadric_decimation(max_faces)
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    print(f"{label}: {len(vertices)} vertices, {len(faces)} faces in viewer")
    if not mesh.has_vertex_colors():
        raise ValueError(f"mesh has no vertex colors: {path}")
    rgb = np.clip(np.asarray(mesh.vertex_colors) * 255, 0, 255).astype(np.uint8)
    trace = go.Mesh3d(
        x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color=color, opacity=0.65, name=label, showlegend=True,
        flatshading=False, lighting={"ambient": 0.68, "diffuse": 0.55,
                                     "specular": 0.08, "roughness": 0.9},
        hoverinfo="skip",
    )
    return trace, rgb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-a", type=Path, required=True)
    parser.add_argument("--mesh-b", type=Path, required=True)
    parser.add_argument("--label-a", default="Video 1")
    parser.add_argument("--label-b", default="Video 2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-faces", type=int, default=250000)
    parser.add_argument("--title", default="AprilTag-aligned 2DGS meshes - pot rim center (mm)")
    args = parser.parse_args()
    a, a_rgb = mesh_trace(args.mesh_a, args.label_a, "#12a489", args.max_faces)
    b, b_rgb = mesh_trace(args.mesh_b, args.label_b, "#ee8a32", args.max_faces)
    theta = np.linspace(0, 2 * np.pi, 129)
    rim_radius = 161.70142218136567 / 2
    rim = go.Scatter3d(
        x=rim_radius * np.cos(theta), y=rim_radius * np.sin(theta),
        z=np.zeros_like(theta), mode="lines", name="Pot rim (design)",
        line={"color": "#333333", "width": 4}, hoverinfo="skip",
    )
    figure = go.Figure(data=[a, b, rim])
    figure.update_layout(
        title={"text": args.title,
               "x": 0.5, "xanchor": "center"},
        scene={"xaxis_title": "X (mm)", "yaxis_title": "Y (mm)",
               "zaxis_title": "Z (mm)", "aspectmode": "data",
               "camera": {"eye": {"x": 1.5, "y": -1.5, "z": 0.9},
                          "up": {"x": 0, "y": 0, "z": 1}}},
        margin={"l": 0, "r": 0, "b": 0, "t": 50},
        legend={"orientation": "h", "y": 0.99, "x": 0.01},
        updatemenus=[{"type": "buttons", "direction": "right", "x": 0.01,
                      "y": 1.09, "buttons": [
                          {"label": "Both", "method": "update",
                           "args": [{"visible": [True, True, True],
                                     "opacity": [0.65, 0.65, 1.0]}]},
                          {"label": args.label_a, "method": "update",
                           "args": [{"visible": [True, False, True],
                                     "opacity": [1.0, 1.0, 1.0]}]},
                          {"label": args.label_b, "method": "update",
                           "args": [{"visible": [False, True, True],
                                     "opacity": [1.0, 1.0, 1.0]}]},
                      ]},
                     {"type": "buttons", "direction": "right", "x": 0.2,
                      "y": 1.09, "buttons": [
                          {"label": "Solid colors", "method": "restyle",
                           "args": [{"vertexcolor": [None, None],
                                     "color": ["#12a489", "#ee8a32"]}, [0, 1]]},
                          {"label": "Original RGB", "method": "restyle",
                           "args": [{"vertexcolor": [a_rgb, b_rgb],
                                     "color": [None, None]}, [0, 1]]},
                      ]}],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(str(args.out), include_plotlyjs=True, full_html=True)
    print(f"viewer: {args.out.resolve()}")


if __name__ == "__main__":
    main()
