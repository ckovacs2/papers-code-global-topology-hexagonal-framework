from shapely import Polygon, Point
import numpy as np


def _bounding_box(L: float) -> Polygon:
    vertices = []
    for i in range(6):
        angle = 2 * np.pi * i / 6 + np.pi / 2
        x = L * np.cos(angle)
        y = L * np.sin(angle)
        vertices.append((x, y))
    vertices = np.array(vertices)
    return Polygon(vertices)


def _construct_reference(L: float, bond_length: float):
    # lattice vectors
    a = (bond_length / 2) * np.array([[np.sqrt(3), -np.sqrt(3)], [3, 3]])
    b = np.array([[np.sqrt(3) / 2, 0], [1 / 2, 1]])

    point_cloud = []
    points = np.arange(-L, L)
    for n1 in points:
        for n2 in points:
            point_cloud.append(n1 * a[:, 0] + n2 * a[:, 1] + b[:, 0])
            point_cloud.append(n1 * a[:, 0] + n2 * a[:, 1] + b[:, 1])
    point_cloud = np.array(point_cloud)
    total = np.concatenate([point_cloud, point_cloud], axis=0)

    # construct bounding box and remove anything outside
    super_hexagon = _bounding_box(L=L)
    super_hexagon_buf = super_hexagon.buffer(0.01 * bond_length, join_style="mitre")
    inside_points = np.array(
        [pt for pt in total if super_hexagon_buf.covers(Point(pt[:2]))]
    )
    return inside_points
