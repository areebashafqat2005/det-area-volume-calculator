"""
Area & Volume with Determinants  (simple version)
Run:  streamlit run app.py
Only this file + requirements.txt are needed.
"""

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Area & Volume with Determinants", page_icon="📐", layout="wide")


# ------------------------------------------------------------------ math
def det_terms(pts):
    """For each pair of consecutive corners, build a 2x2 matrix and take its determinant."""
    n = len(pts)
    rows = []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        m = np.array([a, b])
        rows.append((i + 1, (i + 1) % n + 1, m, np.linalg.det(m)))
    return rows


def area_from_points(pts):
    """Shoelace formula: half the absolute sum of the 2x2 determinants."""
    return abs(sum(r[3] for r in det_terms(pts))) / 2


# ------------------------------------------------------------------ image
def find_corners(img, eps_frac=0.01):
    """Find the biggest shape in the image and return its corner points (pixels)."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:          # shape is dark on light background -> invert
        mask = cv2.bitwise_not(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No shape found. Use a clearer image with good contrast.")
    big = max(contours, key=cv2.contourArea)
    corners = cv2.approxPolyDP(big, eps_frac * cv2.arcLength(big, True), True).reshape(-1, 2)
    shown = img.copy()
    cv2.polylines(shown, [corners.reshape(-1, 1, 2)], True, (0, 0, 255), 3)
    for i, (x, y) in enumerate(corners, 1):
        cv2.circle(shown, (int(x), int(y)), 8, (0, 160, 0), -1)
        cv2.putText(shown, str(i), (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    return corners, shown


# ------------------------------------------------------------------ UI pieces
def transformation_picker(key):
    """Let the user choose a transformation. Returns a 2x2 matrix or None."""
    kind = st.selectbox(
        "Transformation",
        ["None", "Scale", "Stretch", "Shear", "Rotate", "Reflect", "Custom matrix"],
        key=key + "_kind",
    )
    if kind == "None":
        return None
    if kind == "Scale":
        s = st.number_input("Scale factor", value=2.0, key=key + "_s")
        return np.array([[s, 0], [0, s]], float)
    if kind == "Stretch":
        c1, c2 = st.columns(2)
        sx = c1.number_input("Stretch x by", value=2.0, key=key + "_sx")
        sy = c2.number_input("Stretch y by", value=1.0, key=key + "_sy")
        return np.array([[sx, 0], [0, sy]], float)
    if kind == "Shear":
        k = st.number_input("Shear amount", value=1.0, key=key + "_k")
        return np.array([[1, k], [0, 1]], float)
    if kind == "Rotate":
        t = np.radians(st.number_input("Angle (degrees)", value=45.0, key=key + "_t"))
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    if kind == "Reflect":
        axis = st.radio("Reflect across", ["x-axis", "y-axis"], horizontal=True, key=key + "_ax")
        return np.array([[1, 0], [0, -1]], float) if axis == "x-axis" else np.array([[-1, 0], [0, 1]], float)
    c1, c2 = st.columns(2)
    a = c1.number_input("a", value=1.0, key=key + "_a")
    b = c2.number_input("b", value=0.0, key=key + "_b")
    c = c1.number_input("c", value=0.0, key=key + "_c")
    d = c2.number_input("d", value=1.0, key=key + "_d")
    return np.array([[a, b], [c, d]], float)


def draw(ax_pts, labels, colors):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for pts, label, color in zip(ax_pts, labels, colors):
        closed = np.vstack([pts, pts[0]])
        ax.fill(closed[:, 0], closed[:, 1], alpha=0.3, color=color, label=label)
        ax.plot(closed[:, 0], closed[:, 1], "o-", color=color)
    for i, (x, y) in enumerate(ax_pts[0], 1):
        ax.annotate(str(i), (x, y), textcoords="offset points", xytext=(5, 5))
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.legend()
    return fig


def analyze(pts, unit, key):
    """Show the matrix, determinants, area, plot, transformation and volume."""
    pts = np.array(pts, float)

    # Step 1 -------------------------------------------------------------
    st.header("Step 1: Coordinates as a matrix")
    st.write("Each row is one corner of the shape: (x, y).")
    st.dataframe(
        pd.DataFrame(np.round(pts, 2), columns=["x", "y"], index=range(1, len(pts) + 1)),
        use_container_width=False,
    )

    # Step 2 -------------------------------------------------------------
    st.header("Step 2: Determinant of each pair of corners")
    st.write(
        "Take two neighbouring corners, put them in a 2×2 matrix, and find its determinant: "
        "det = x₁·y₂ − x₂·y₁"
    )
    terms = det_terms(pts)
    table = pd.DataFrame(
        {
            "Corners": [f"{i} → {j}" for i, j, _, _ in terms],
            "2×2 matrix": [str(np.round(m, 2).tolist()) for _, _, m, _ in terms],
            "Determinant": [round(d, 2) for _, _, _, d in terms],
        }
    )
    st.dataframe(table, hide_index=True)
    total = sum(r[3] for r in terms)

    # Step 3 -------------------------------------------------------------
    st.header("Step 3: Area")
    area = abs(total) / 2
    st.latex(rf"\text{{Area}} = \tfrac{{1}}{{2}}\,|{total:.2f}| = {area:.2f}")
    st.metric(f"Area ({unit}²)", f"{area:,.2f}")
    st.pyplot(draw([pts], ["Shape"], ["tab:blue"]))

    # Step 4 -------------------------------------------------------------
    st.header("Step 4: Transformation (optional)")
    M = transformation_picker(key)
    new_pts, new_area = None, None
    if M is not None:
        det_m = np.linalg.det(M)
        new_pts = pts @ M.T
        new_area = area_from_points(new_pts)
        st.latex(
            rf"M=\begin{{bmatrix}}{M[0,0]:.2f}&{M[0,1]:.2f}\\{M[1,0]:.2f}&{M[1,1]:.2f}\end{{bmatrix}}"
            rf",\quad \det(M)={det_m:.3f}"
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Original area", f"{area:,.2f}")
        c2.metric("New area", f"{new_area:,.2f}")
        c3.metric("|det(M)| × original", f"{abs(det_m) * area:,.2f}")
        st.caption("New area = |det(M)| × original area. The determinant of the matrix is the area scale factor.")
        if abs(det_m) < 1e-9:
            st.warning("det(M) = 0: the shape is flattened to a line, so its area becomes 0.")
        elif det_m < 0:
            st.info("det(M) is negative: the shape is flipped, but the area only changes by |det(M)|.")
        st.pyplot(draw([pts, new_pts], ["Original", "Transformed"], ["tab:blue", "tab:orange"]))

    # Step 5 -------------------------------------------------------------
    st.header("Step 5: Volume (optional)")
    st.write("Give the shape a height or thickness. The shape becomes a prism: **Volume = area × height**.")
    h = st.number_input(f"Height ({unit})", min_value=0.0, value=10.0, key=key + "_h")
    c1, c2 = st.columns(2)
    c1.metric(f"Volume ({unit}³)", f"{area * h:,.2f}")
    if new_area is not None:
        c2.metric(f"Volume after transformation ({unit}³)", f"{new_area * h:,.2f}")


# ------------------------------------------------------------------ page
st.title("📐 Area & Volume with Determinants")
st.caption("Area = ½ × (sum of 2×2 determinants of neighbouring corners).  Volume = area × height.")

c1, c2 = st.columns([2, 1])
mode = c1.radio("Choose input", ["🖼️ Image", "✏️ Coordinates"], horizontal=True)
unit = c2.selectbox("Unit", ["m", "cm", "ft", "units"])
st.markdown("---")

if mode.startswith("🖼️"):
    st.write(
        "Upload a **top-down picture of one filled shape on a plain background** "
        "(PNG or JPG, dark shape on white works best)."
    )
    file = st.file_uploader("Upload image", type=["png", "jpg", "jpeg", "bmp"])
    width = st.number_input(f"Real width of the whole picture ({unit})", min_value=0.001, value=100.0)
    with st.expander("Advanced"):
        eps = st.slider("Corner sensitivity (lower = more corners)", 0.002, 0.05, 0.01, 0.002)
    if file is None:
        st.info("Upload an image to begin.")
    else:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("Could not read that image.")
        else:
            try:
                corners, shown = find_corners(img, eps)
                if len(corners) < 3:
                    st.error("Fewer than 3 corners found. Try a clearer image.")
                else:
                    a, b = st.columns(2)
                    a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Your image")
                    b.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB),
                            caption=f"Detected {len(corners)} corners")
                    s = width / img.shape[1]                      # real units per pixel
                    h_img = img.shape[0]
                    real = np.column_stack([corners[:, 0] * s, (h_img - corners[:, 1]) * s])
                    analyze(real, unit, "img")
            except ValueError as e:
                st.error(str(e))
else:
    st.write("Type one corner per line as `x, y`, going around the shape in order.")
    text = st.text_area("Corners", "0, 0\n40, 0\n50, 30\n10, 35", height=150)
    try:
        pts = [
            [float(v) for v in ln.replace(",", " ").split()[:2]]
            for ln in text.strip().splitlines()
            if ln.strip()
        ]
        if any(len(p) != 2 for p in pts):
            raise ValueError
        if len(pts) < 3:
            st.warning("Enter at least 3 corners.")
        else:
            analyze(pts, unit, "xy")
    except ValueError:
        st.error("Each line must look like:  12.5, 30")
