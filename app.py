"""
Streamlit front end for the Determinant Toolkit.
Run locally:  streamlit run app.py
Needs determinant_toolkit.py and image_area.py in the same folder.
"""

import struct

import cv2
import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from determinant_toolkit import cube_mesh, mesh_volume, polygon_area
from image_area import find_corners

st.set_page_config(page_title="Determinant Toolkit", page_icon="📐", layout="wide")

st.title("📐 Determinant Toolkit")
st.caption(
    "Measure area and volume with linear algebra. "
    "|det| of 2 vectors = parallelogram area, |det| of 3 vectors = parallelepiped volume."
)

with st.sidebar:
    st.header("Units")
    unit = st.selectbox("Length unit", ["m", "ft", "cm"])
    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "- Area: shoelace formula, a sum of 2×2 determinants\n"
        "- Volume: sum of 3×3 determinants ÷ 6 over mesh triangles\n"
        "- det(M): how a matrix scales area"
    )

# Conversion of area to other common land units (from square metres)
TO_SQM = {"m": 1.0, "ft": 0.092903, "cm": 0.0001}


def show_area_metrics(area_in_unit2):
    sqm = area_in_unit2 * TO_SQM[unit]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Area ({unit}²)", f"{area_in_unit2:,.2f}")
    c2.metric("Square metres", f"{sqm:,.2f}")
    c3.metric("Acres", f"{sqm / 4046.86:,.4f}")
    c4.metric("Marla", f"{sqm / 505.857:,.2f}")


def parse_stl(data: bytes) -> np.ndarray:
    """Parse binary or ASCII STL bytes into an (n, 3, 3) triangle array."""
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n:                       # binary STL
            tris = np.empty((n, 3, 3))
            for i in range(n):
                vals = struct.unpack("<12fH", data[84 + 50 * i: 134 + 50 * i])
                tris[i] = np.array(vals[3:12]).reshape(3, 3)
            return tris
    verts = []                                             # ASCII STL
    for line in data.decode("utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0] == "vertex":
            verts.append([float(v) for v in parts[1:4]])
    if not verts or len(verts) % 3:
        raise ValueError("Could not read this STL file.")
    return np.array(verts).reshape(-1, 3, 3)


tab_img, tab_xy, tab_vol, tab_mat = st.tabs(
    ["🖼️ Area from image", "✏️ Area from coordinates", "🧊 3D volume", "🔁 Transformation checker"]
)

# ---------------------------------------------------------------- Tab 1
with tab_img:
    st.subheader("Area from a picture")
    st.write(
        "Upload a top-down picture with **one clear shape on a plain background** "
        "(PNG/JPG). Then give the real-world scale."
    )
    file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "bmp", "tiff"])
    c1, c2 = st.columns(2)
    scale_mode = c1.radio(
        "Scale",
        [f"Full image width in {unit}", f"{unit} per pixel", "Pixels only"],
    )
    eps = c2.slider("Corner sensitivity (lower = more corners)", 0.002, 0.05, 0.01, 0.002)

    scale = None
    if scale_mode.startswith("Full image"):
        width_real = st.number_input(f"Real width of the whole image ({unit})", 0.001, value=100.0)
    elif scale_mode.endswith("per pixel"):
        scale = st.number_input(f"{unit} per pixel", 0.00001, value=0.1, format="%.5f")

    if file is not None:
        arr = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not read that image.")
        else:
            try:
                corners, annotated = find_corners(img, eps)
                if len(corners) < 3:
                    st.error("Fewer than 3 corners found. Lower the sensitivity or use a clearer image.")
                else:
                    if scale_mode.startswith("Full image"):
                        scale = width_real / img.shape[1]
                    area_px = polygon_area(corners)
                    left, right = st.columns(2)
                    left.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original")
                    right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                caption=f"Detected: {len(corners)} corners")
                    if scale:
                        show_area_metrics(area_px * scale ** 2)
                    else:
                        st.metric("Area (pixels²)", f"{area_px:,.0f}")
                        st.info("Choose a scale option to get real-world units.")
                    with st.expander("Corner coordinates (pixels)"):
                        st.dataframe({"x": corners[:, 0], "y": corners[:, 1]})
            except ValueError as e:
                st.error(str(e))
    else:
        st.info("Upload an image to begin.")

# ---------------------------------------------------------------- Tab 2
with tab_xy:
    st.subheader("Area from corner coordinates")
    st.write("Enter one corner per line as `x, y`, in order around the boundary.")
    default = "0, 0\n40, 0\n50, 30\n10, 35"
    text = st.text_area("Corners", default, height=160)
    try:
        pts = [tuple(float(v) for v in ln.replace(",", " ").split()[:2])
               for ln in text.strip().splitlines() if ln.strip()]
        if len(pts) < 3:
            st.warning("Enter at least 3 corners.")
        else:
            show_area_metrics(polygon_area(pts))
            fig, ax = plt.subplots(figsize=(5, 4))
            xs, ys = zip(*(pts + [pts[0]]))
            ax.fill(xs, ys, alpha=0.3)
            ax.plot(xs, ys, "o-")
            for i, (x, y) in enumerate(pts, 1):
                ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5))
            ax.set_aspect("equal")
            ax.set_xlabel(unit); ax.set_ylabel(unit); ax.grid(alpha=0.3)
            st.pyplot(fig)
    except ValueError:
        st.error("Each line must look like: 12.5, 30")

# ---------------------------------------------------------------- Tab 3
with tab_vol:
    st.subheader("Volume of a 3D object")
    source = st.radio("Source", ["Box (enter dimensions)", "Upload STL file"], horizontal=True)
    tris = None
    if source.startswith("Box"):
        c1, c2, c3 = st.columns(3)
        L = c1.number_input(f"Length ({unit})", 0.01, value=5.0)
        W = c2.number_input(f"Width ({unit})", 0.01, value=3.0)
        H = c3.number_input(f"Height ({unit})", 0.01, value=2.0)
        tris = cube_mesh(1.0) * np.array([L, W, H])
    else:
        stl = st.file_uploader("Upload .stl", type=["stl"])
        if stl:
            try:
                tris = parse_stl(stl.read())
                st.success(f"Loaded {len(tris):,} triangles.")
            except Exception as e:
                st.error(str(e))
    if tris is not None:
        vol = mesh_volume(tris)
        density = st.number_input("Density (g/cm³, PLA ≈ 1.24)", 0.01, value=1.24)
        vol_cm3 = vol * {"m": 1e6, "ft": 28316.8, "cm": 1.0}[unit]
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Volume ({unit}³)", f"{vol:,.3f}")
        c2.metric("Volume (cm³)", f"{vol_cm3:,.2f}")
        c3.metric("Weight (g)", f"{vol_cm3 * density:,.1f}")
        st.caption("Assumes a solid, closed mesh. Hollow or open models give wrong results.")

# ---------------------------------------------------------------- Tab 4
with tab_mat:
    st.subheader("What does a 2×2 matrix do to area?")
    presets = {
        "Custom": [[1, 0], [0, 1]],
        "Stretch (2x, 3y)": [[2, 0], [0, 3]],
        "Shear": [[1, 1], [0, 1]],
        "Reflection": [[-1, 0], [0, 1]],
        "Flatten (singular)": [[1, 2], [2, 4]],
    }
    choice = st.selectbox("Preset", list(presets))
    base = presets[choice]
    c1, c2 = st.columns(2)
    a = c1.number_input("a", value=float(base[0][0]), key=f"a{choice}")
    b = c2.number_input("b", value=float(base[0][1]), key=f"b{choice}")
    c = c1.number_input("c", value=float(base[1][0]), key=f"c{choice}")
    d = c2.number_input("d", value=float(base[1][1]), key=f"d{choice}")
    M = np.array([[a, b], [c, d]])
    det = np.linalg.det(M)
    m1, m2 = st.columns(2)
    m1.metric("det(M)", f"{det:.3f}")
    m2.metric("Area scale factor", f"{abs(det):.3f}")
    if abs(det) < 1e-12:
        st.warning("det = 0: the square is flattened to a line. The map cannot be undone.")
    elif det < 0:
        st.info("det < 0: orientation is flipped (a reflection).")
    else:
        st.success("det > 0: orientation preserved.")

    sq = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], dtype=float)
    out = M @ sq
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.fill(sq[0], sq[1], alpha=0.3, label="Unit square (area 1)")
    ax.fill(out[0], out[1], alpha=0.3, label=f"Transformed (area {abs(det):.2f})")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
    st.pyplot(fig)
