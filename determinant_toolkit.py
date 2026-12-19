"""
Determinant Toolkit: measuring area and volume with linear algebra
-------------------------------------------------------------------
Key idea:
  |det| of 2 vectors in 2D  = area of the parallelogram they span
  |det| of 3 vectors in 3D  = volume of the parallelepiped they span

Tools:
  1. Land plot area calculator   (2D, shoelace formula = sum of 2x2 determinants)
  2. 3D mesh volume calculator   (sum of 3x3 determinants / 6)
  3. Transformation scaling checker (det(M) = area scale factor)

Only NumPy is required. Run:  python determinant_toolkit.py
Optional: pip install trimesh   to load real STL files (see load_stl).
"""

import numpy as np


# ---------------------------------------------------------------
# Part 1: 2D area
# ---------------------------------------------------------------
def parallelogram_area(u, v):
    """Area of the parallelogram spanned by 2D vectors u and v."""
    return abs(np.linalg.det(np.array([u, v], dtype=float)))


def triangle_area(p, q, r):
    """Triangle area = half the parallelogram spanned by (q-p) and (r-p)."""
    p, q, r = map(np.array, (p, q, r))
    return parallelogram_area(q - p, r - p) / 2


def polygon_area(points):
    """
    Area of any simple polygon (shoelace formula).
    Sum the 2x2 determinants of consecutive corners, then halve.
    Corners must be listed in order around the boundary.
    """
    pts = np.array(points, dtype=float)
    total = 0.0
    for i in range(len(pts)):
        pair = np.array([pts[i], pts[(i + 1) % len(pts)]])
        total += np.linalg.det(pair)
    return abs(total) / 2


# ---------------------------------------------------------------
# Part 2: 3D volume
# ---------------------------------------------------------------
def parallelepiped_volume(a, b, c):
    """Volume of the parallelepiped spanned by 3D vectors a, b, c."""
    return abs(np.linalg.det(np.array([a, b, c], dtype=float)))


def tetrahedron_volume(p, q, r, s):
    """Tetrahedron = 1/6 of the parallelepiped on its edge vectors."""
    p, q, r, s = map(np.array, (p, q, r, s))
    return parallelepiped_volume(q - p, r - p, s - p) / 6


def mesh_volume(triangles):
    """
    Volume of a closed triangle mesh.
    triangles: array of shape (n, 3, 3), each entry = 3 corners of a triangle.
    Each triangle + the origin forms a tetrahedron with signed volume
    det[a b c] / 6. Pieces outside the object cancel, leaving the true volume.
    """
    tris = np.asarray(triangles, dtype=float)
    signed = np.linalg.det(tris) / 6.0   # det of all n 3x3 matrices at once
    return abs(signed.sum())


def cube_mesh(side=1.0):
    """Triangle mesh of an axis-aligned cube (12 triangles), for testing."""
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)],
                 dtype=float) * side
    # vertex index = 4*x + 2*y + z
    faces = [
        (0, 2, 3), (0, 3, 1),  # x = 0
        (4, 5, 7), (4, 7, 6),  # x = 1
        (0, 1, 5), (0, 5, 4),  # y = 0
        (2, 6, 7), (2, 7, 3),  # y = 1
        (0, 4, 6), (0, 6, 2),  # z = 0
        (1, 3, 7), (1, 7, 5),  # z = 1
    ]
    return np.array([[v[i] for i in f] for f in faces])


def load_stl(path):
    """Load an STL file as an (n, 3, 3) triangle array (needs trimesh)."""
    import trimesh
    mesh = trimesh.load(path)
    return mesh.triangles


# ---------------------------------------------------------------
# Part 3: transformation scaling
# ---------------------------------------------------------------
def describe_transform(M, name="M"):
    """Report how a 2x2 matrix scales area and whether it is invertible."""
    d = np.linalg.det(M)
    print(f"{name} = {M.tolist()}")
    print(f"  det = {d:.3f}  -> areas are multiplied by {abs(d):.3f}")
    if abs(d) < 1e-12:
        print("  det = 0: shape is flattened to a line; the map is NOT invertible")
    elif d < 0:
        print("  det < 0: orientation is flipped (a reflection is involved)")
    else:
        print("  det > 0: orientation preserved")


# ---------------------------------------------------------------
# Demo and self-tests
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("=== Part 1: area ===")
    print("Parallelogram (3,0),(1,2):", parallelogram_area([3, 0], [1, 2]), "(expect 6)")
    print("Triangle (0,0),(4,0),(0,3):", triangle_area((0, 0), (4, 0), (0, 3)), "(expect 6)")
    plot = [(0, 0), (40, 0), (50, 30), (10, 35)]   # metres
    area = polygon_area(plot)
    print(f"Land plot area: {area:.1f} m^2  = {area / 4046.86:.4f} acres")
    print(f"  = {area / 505.857:.2f} marla")

    print("\n=== Part 2: volume ===")
    print("Unit cube via mesh:", round(mesh_volume(cube_mesh(1)), 6), "(expect 1)")
    print("Cube side 2 via mesh:", round(mesh_volume(cube_mesh(2)), 6), "(expect 8)")
    print("Tetrahedron (0,0,0),(1,0,0),(0,1,0),(0,0,1):",
          round(tetrahedron_volume((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), 6),
          "(expect 0.166667)")
    vol_cm3 = mesh_volume(cube_mesh(5))            # 5 cm cube
    density = 1.24                                  # g/cm^3, typical PLA plastic
    print(f"5 cm solid cube: {vol_cm3:.0f} cm^3 -> {vol_cm3 * density:.0f} g of PLA")

    print("\n=== Part 3: transformations ===")
    describe_transform(np.array([[2, 0], [0, 3]]), "Stretch")
    describe_transform(np.array([[1, 1], [0, 1]]), "Shear")
    describe_transform(np.array([[-1, 0], [0, 1]]), "Reflection")
    describe_transform(np.array([[1, 2], [2, 4]]), "Flatten")

    # Check: transform the unit square and measure the result
    M = np.array([[2, 1], [0, 3]])
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]).T
    new_area = polygon_area((M @ square).T)
    print(f"\nUnit square mapped by M has area {new_area:.1f}, det(M) = {np.linalg.det(M):.1f}")
