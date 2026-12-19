"""
Area & Volume using Determinants  (simple version)
Run:  streamlit run app.py
"""

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Area & Volume using Determinants", page_icon="📐")


def fmt(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def latex_det(m):
    rows = r" \\ ".join(" & ".join(fmt(v) for v in row) for row in m)
    return r"\begin{vmatrix} " + rows + r" \end{vmatrix}"


# ------------------------------------------------------------ the core idea
def triangle_determinants(pts):
    """Join corner 1 to every other corner. Each triangle gives a 2x2 determinant."""
    out = []
    for i in range(1, len(pts) - 1):
        u = pts[i] - pts[0]            # vector from corner 1 to corner i+1
        v = pts[i + 1] - pts[0]        # vector from corner 1 to corner i+2
        out.append((u, v, np.linalg.det(np.array([u, v]))))
    return out


def area_of(pts):
    return abs(sum(d for _, _, d in triangle_determinants(pts))) / 2


# ------------------------------------------------------------ image -> corners
def find_corners(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if edge.mean() > 127:                       # dark shape on white background
        mask = cv2.bitwise_not(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No shape found. Use a clearer picture.")
    big = max(contours, key=cv2.contourArea)
    return cv2.approxPolyDP(big, 0.01 * cv2.arcLength(big, True), True).reshape(-1, 2)


def draw_on_image(img, corners):
    out = img.copy()
    cv2.polylines(out, [corners.reshape(-1, 1, 2)], True, (0, 0, 255), 3)
    for i, (x, y) in enumerate(corners, 1):
        cv2.circle(out, (int(x), int(y)), 8, (0, 160, 0), -1)
        cv2.putText(out, str(i), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
    return out


# ------------------------------------------------------------ plots
def plot_shape(pts):
    fig, ax = plt.subplots(figsize=(5, 4))
    closed = np.vstack([pts, pts[0]])
    ax.fill(closed[:, 0], closed[:, 1], color="#6366f1", alpha=0.3)
    ax.plot(closed[:, 0], closed[:, 1], "o-", color="#312e81", lw=2)
    for i in range(2, len(pts) - 1):                       # lines from corner 1
        ax.plot([pts[0][0], pts[i][0]], [pts[0][1], pts[i][1]], "--", color="gray", lw=1)
    for n, (x, y) in enumerate(pts, 1):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(6, 6), color="red", fontweight="bold")
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    return fig


def plot_two(old, new):
    fig, ax = plt.subplots(figsize=(5, 4))
    for p, name, c in ((old, "Original", "#6366f1"), (new, "After transformation", "#f59e0b")):
        closed = np.vstack([p, p[0]])
        ax.fill(closed[:, 0], closed[:, 1], color=c, alpha=0.3, label=name)
        ax.plot(closed[:, 0], closed[:, 1], "o-", color=c)
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
    return fig


# ------------------------------------------------------------ page
st.title("📐 Area & Volume using Determinants")
st.write("Join corner 1 to every other corner to make triangles. "
         "The **determinant** of each triangle's two edge vectors gives its area.")

mode = st.sidebar.radio("Input", ["✏️ Coordinates", "🖼️ Image"])
unit = st.sidebar.selectbox("Unit", ["m", "cm", "ft", "units"])
height = st.sidebar.number_input(f"Height for volume ({unit})", min_value=0.0, value=10.0)

pts = None
if mode.startswith("✏️"):
    st.sidebar.caption("One corner per line: x, y (go around the shape in order)")
    text = st.sidebar.text_area("Corners", "0, 0\n40, 0\n50, 30\n10, 35", height=150)
    try:
        rows = [[float(v) for v in ln.replace(",", " ").split()[:2]] for ln in text.splitlines() if ln.strip()]
        if len(rows) >= 3 and all(len(r) == 2 for r in rows):
            pts = np.array(rows)
        else:
            st.sidebar.warning("Enter at least 3 corners as: x, y")
    except ValueError:
        st.sidebar.error("Each line must look like: 12.5, 30")
else:
    st.sidebar.caption("Top-down picture with one filled shape on a plain background.")
    file = st.sidebar.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    width = st.sidebar.number_input(f"Real width of the whole picture ({unit})", min_value=0.001, value=100.0)
    if file is not None:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        try:
            corners = find_corners(img)
            scale = width / img.shape[1]
            pts = np.column_stack([corners[:, 0] * scale, (img.shape[0] - corners[:, 1]) * scale])
            c1, c2 = st.columns(2)
            c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Your picture")
            c2.image(cv2.cvtColor(draw_on_image(img, corners), cv2.COLOR_BGR2RGB), caption="Corners found")
        except ValueError as e:
            st.error(str(e))

if pts is None:
    st.info("👈 Enter corners (or upload a picture) in the sidebar to begin.")
    st.stop()

# ---- Step 1
st.header("Step 1: Corners as a matrix")
st.write("Each row is one corner (x, y).")
st.dataframe(pd.DataFrame(np.round(pts, 2), columns=["x", "y"], index=range(1, len(pts) + 1)), width=250)

# ---- Step 2
st.header("Step 2: Determinant of each triangle")
st.write("For triangle k: **u** = corner (k+1) − corner 1, **v** = corner (k+2) − corner 1. "
         "Put u and v in a 2×2 matrix and take the determinant.")
dets = triangle_determinants(pts)
for k, (u, v, d) in enumerate(dets, 1):
    st.latex(rf"\text{{Triangle {k}: }}" + latex_det([u, v]) + rf" = {fmt(d)}")

# ---- Step 3
st.header("Step 3: Area")
total = sum(d for _, _, d in dets)
area = abs(total) / 2
st.latex(rf"\text{{Area}} = \tfrac{{1}}{{2}}\,\left|\,{' + '.join(fmt(d) for _, _, d in dets)}\,\right| = {fmt(area)}\ \text{{{unit}}}^2".replace("+ -", "- "))
st.metric(f"Area ({unit}²)", f"{area:,.2f}")
if any(d < 0 for _, _, d in dets) and any(d > 0 for _, _, d in dets):
    st.caption("Some determinants are negative because the shape bends inwards. "
               "They cancel correctly, so the total is still right.")
fig = plot_shape(pts)
st.pyplot(fig)
plt.close(fig)

# ---- Step 4
st.header("Step 4: Volume")
st.write(f"Give the shape a height of **{height:g} {unit}**. **Volume = area × height.**")
u, v, d2 = dets[0]
d3 = np.linalg.det(np.array([[u[0], u[1], 0], [v[0], v[1], 0], [0, 0, height]]))
st.write("The 3×3 determinant gives the same thing. Example for Triangle 1:")
st.latex(latex_det([[u[0], u[1], 0], [v[0], v[1], 0], [0, 0, height]]) + rf" = {fmt(d3)}"
         rf"\ \Rightarrow\ \text{{prism}} = \tfrac{{1}}{{2}}|{fmt(d3)}| = {fmt(abs(d3) / 2)}")
st.metric(f"Volume ({unit}³)", f"{area * height:,.2f}")

# ---- Step 5
st.header("Step 5: Transformation (optional)")
st.write("A 2×2 matrix **M** moves every corner. The new area is **|det(M)| × old area**.")
kind = st.selectbox("Transformation", ["None", "Scale", "Stretch", "Shear", "Rotate", "Reflect"])
M = None
if kind == "Scale":
    s = st.number_input("Scale factor", value=2.0)
    M = np.array([[s, 0], [0, s]])
elif kind == "Stretch":
    c1, c2 = st.columns(2)
    M = np.array([[c1.number_input("x by", value=2.0), 0], [0, c2.number_input("y by", value=1.0)]])
elif kind == "Shear":
    M = np.array([[1, st.number_input("Shear amount", value=1.0)], [0, 1]])
elif kind == "Rotate":
    t = np.radians(st.number_input("Angle (degrees)", value=45.0))
    M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
elif kind == "Reflect":
    M = np.array([[1, 0], [0, -1]]) if st.radio("Across", ["x-axis", "y-axis"], horizontal=True) == "x-axis" \
        else np.array([[-1, 0], [0, 1]])

if M is not None:
    new_pts = pts @ M.T
    det_m = np.linalg.det(M)
    st.latex(r"M = \begin{bmatrix} " + rf"{fmt(M[0,0])} & {fmt(M[0,1])} \\ {fmt(M[1,0])} & {fmt(M[1,1])}"
             + r" \end{bmatrix},\quad \det(M) = " + rf"{det_m:.3f}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Old area", f"{area:,.2f}")
    c2.metric("New area", f"{area_of(new_pts):,.2f}")
    c3.metric("|det(M)| × old", f"{abs(det_m) * area:,.2f}")
    fig = plot_two(pts, new_pts)
    st.pyplot(fig)
    plt.close(fig)
