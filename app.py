"""
Area & Volume with Determinants
Run:  streamlit run app.py
Needs only this file + requirements.txt
"""

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Area & Volume with Determinants", page_icon="📐", layout="wide")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(120deg,#4f46e5 0%,#0891b2 100%);
           padding: 1.6rem 2rem; border-radius: 18px; color: white; margin-bottom: 1.2rem;}
    .hero h1 {margin: 0; font-size: 2.1rem; color: white;}
    .hero p {margin: .4rem 0 0 0; font-size: 1.05rem; opacity: .92;}
    div[data-testid="stMetric"] {background: rgba(128,128,128,.08);
           border: 1px solid rgba(128,128,128,.25); padding: .9rem 1.1rem; border-radius: 14px;}
    .stTabs [data-baseweb="tab"] {font-size: 1.02rem; padding: .5rem 1rem;}
    .step-note {background: rgba(79,70,229,.10); border-left: 4px solid #4f46e5;
           padding: .7rem 1rem; border-radius: 8px; margin: .3rem 0 1rem 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = ["#6366f1", "#06b6d4", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6"]


# =========================================================== helpers: formatting
def fmt(x):
    s = f"{x:,.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def vmatrix(m):
    """LaTeX for a determinant (vertical bars) of a matrix."""
    body = r" \\ ".join(" & ".join(fmt(v).replace(",", "") for v in row) for row in m)
    return r"\begin{vmatrix} " + body + r" \end{vmatrix}"


def bmatrix(m):
    body = r" \\ ".join(" & ".join(fmt(v).replace(",", "") for v in row) for row in m)
    return r"\begin{bmatrix} " + body + r" \end{bmatrix}"


# =========================================================== math: triangles + determinants
def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


def in_triangle(p, a, b, c, tol):
    return (cross2(b - a, p - a) >= -tol and cross2(c - b, p - b) >= -tol
            and cross2(a - c, p - c) >= -tol)


def triangulate(pts):
    """Cut a polygon into triangles (ear clipping). Returns index triples."""
    pts = np.asarray(pts, float)
    n = len(pts)
    ext = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1e-9)
    tol = 1e-9 * ext * ext
    idx = list(range(n))
    twice_area = sum(cross2(pts[i], pts[(i + 1) % n]) for i in range(n))
    if twice_area < 0:                       # make the corner order counter-clockwise
        idx.reverse()
    tris, guard = [], 0
    while len(idx) > 3 and guard < 10 * n:
        guard += 1
        m, found = len(idx), False
        for k in range(m):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = pts[i], pts[j], pts[l]
            cr = cross2(b - a, c - b)
            if abs(cr) <= tol:               # straight-through corner, no triangle needed
                idx.pop(k); found = True; break
            if cr < 0:                       # reflex corner, cannot be an ear
                continue
            blocked = any(
                in_triangle(pts[p], a, b, c, tol)
                and not any(np.allclose(pts[p], q) for q in (a, b, c))
                for p in idx if p not in (i, j, l)
            )
            if blocked:
                continue
            tris.append((i, j, l)); idx.pop(k); found = True; break
        if not found:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    elif len(idx) > 3:                       # fallback: fan from first corner
        tris += [(idx[0], idx[t], idx[t + 1]) for t in range(1, len(idx) - 1)]
    return tris


def is_simple(pts):
    """True if no two edges of the polygon cross each other."""
    n = len(pts)

    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            a, b, c, d = pts[i], pts[(i + 1) % n], pts[j], pts[(j + 1) % n]
            if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                return False
    return True


def triangle_data(pts, tris):
    """For each triangle: edge vectors u, v, the 2x2 matrix [u; v] and its determinant."""
    pts = np.asarray(pts, float)
    out = []
    for t, (i, j, l) in enumerate(tris, 1):
        u, v = pts[j] - pts[i], pts[l] - pts[i]
        m = np.array([u, v])
        d = np.linalg.det(m)
        out.append({"n": t, "idx": (i, j, l), "u": u, "v": v, "m": m, "det": d, "area": abs(d) / 2})
    return out


def total_area(pts):
    pts = np.asarray(pts, float)
    return sum(r["area"] for r in triangle_data(pts, triangulate(pts)))


# =========================================================== image
def find_corners(img, eps_frac=0.01):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 127:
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


# =========================================================== plots
def style_axes(ax):
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_triangles(pts, tris):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for k, (i, j, l) in enumerate(tris):
        tri = pts[[i, j, l]]
        ax.fill(tri[:, 0], tri[:, 1], facecolor=PALETTE[k % len(PALETTE)], alpha=0.40,
                edgecolor="#374151", lw=0.8)
        c = tri.mean(axis=0)
        ax.text(c[0], c[1], f"T{k + 1}", ha="center", va="center", fontsize=10, fontweight="bold")
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], "-", color="#1f2937", lw=2)
    ax.scatter(pts[:, 0], pts[:, 1], color="#1f2937", zorder=3)
    for n, (x, y) in enumerate(pts, 1):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(6, 6),
                    fontsize=10, color="#b91c1c", fontweight="bold")
    style_axes(ax)
    fig.tight_layout()
    return fig


def plot_compare(old, new):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for pts, label, color in ((old, "Original", "#4f46e5"), (new, "Transformed", "#f59e0b")):
        closed = np.vstack([pts, pts[0]])
        ax.fill(closed[:, 0], closed[:, 1], color=color, alpha=0.30, label=label)
        ax.plot(closed[:, 0], closed[:, 1], "o-", color=color, lw=2)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.legend()
    style_axes(ax)
    fig.tight_layout()
    return fig


# =========================================================== transformation picker
def transformation_picker(key):
    kind = st.selectbox(
        "Choose a transformation",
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
        ax_ = st.radio("Reflect across", ["x-axis", "y-axis"], horizontal=True, key=key + "_ax")
        return np.array([[1, 0], [0, -1]], float) if ax_ == "x-axis" else np.array([[-1, 0], [0, 1]], float)
    c1, c2 = st.columns(2)
    a = c1.number_input("a", value=1.0, key=key + "_a")
    b = c2.number_input("b", value=0.0, key=key + "_b")
    c = c1.number_input("c", value=0.0, key=key + "_c")
    d = c2.number_input("d", value=1.0, key=key + "_d")
    return np.array([[a, b], [c, d]], float)


# =========================================================== header
st.markdown(
    """
    <div class="hero">
      <h1>📐 Area &amp; Volume with Determinants</h1>
      <p>Cut any shape into triangles. The determinant of two edge vectors gives the area of a parallelogram,
      and half of it is the triangle. Add the triangles to get the area of the whole shape.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================== sidebar inputs
pts = None
image_preview = None

with st.sidebar:
    st.header("⚙️ Input")
    mode = st.radio("Input method", ["🖼️ Image", "✏️ Coordinates"])
    unit = st.selectbox("Unit", ["m", "cm", "ft", "units"])
    height = st.number_input(f"Height for volume ({unit})", min_value=0.0, value=10.0)
    st.markdown("---")

    if mode.startswith("🖼️"):
        st.caption("Top-down picture, one filled shape, plain background (dark on white is best).")
        file = st.sidebar.file_uploader("Upload image", type=["png", "jpg", "jpeg", "bmp"])
        width = st.number_input(f"Real width of the whole picture ({unit})", min_value=0.001, value=100.0)
        if file is not None:
            img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.error("Could not read that image.")
            else:
                try:
                    corners, shown = find_corners(img)
                    if len(corners) < 3:
                        st.error("Fewer than 3 corners found. Try a clearer image.")
                    else:
                        s = width / img.shape[1]
                        pts = np.column_stack([corners[:, 0] * s, (img.shape[0] - corners[:, 1]) * s])
                        image_preview = (img, shown, len(corners))
                except ValueError as e:
                    st.error(str(e))
    else:
        st.caption("One corner per line as `x, y`, going around the shape in order.")
        text = st.text_area("Corners", "0, 0\n40, 0\n50, 30\n10, 35", height=170)
        try:
            raw = [[float(v) for v in ln.replace(",", " ").split()[:2]]
                   for ln in text.strip().splitlines() if ln.strip()]
            if any(len(p) != 2 for p in raw):
                raise ValueError
            if len(raw) < 3:
                st.warning("Enter at least 3 corners.")
            else:
                pts = np.array(raw, float)
        except ValueError:
            st.error("Each line must look like:  12.5, 30")

    with st.expander("How it works"):
        st.markdown(
            "1. Corners are written as a **matrix**.\n"
            "2. The shape is cut into **triangles**.\n"
            "3. Each triangle gives two vectors **u** and **v**.\n"
            "4. **det[u; v]** = area of the parallelogram, so the triangle = ½ |det|.\n"
            "5. Add all triangles = area of the shape.\n"
            "6. For volume, a **3×3 determinant** with height gives each prism."
        )

# =========================================================== landing page
if pts is None:
    st.subheader("How to use")
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("### 1️⃣ Give a shape")
        st.write("Upload a picture, or type the corner coordinates in the sidebar.")
    with c2.container(border=True):
        st.markdown("### 2️⃣ See the determinants")
        st.write("The shape is split into triangles and each one is solved with a 2×2 determinant.")
    with c3.container(border=True):
        st.markdown("### 3️⃣ Get area and volume")
        st.write("Also try a transformation and see how det(M) scales the area.")
    st.stop()

# =========================================================== computation
if not is_simple(pts):
    st.warning("⚠️ The edges of this shape cross each other, so the area is not well defined. "
               "List the corners in order around the outline (clockwise or anticlockwise).")
tris = triangulate(pts)
rows = triangle_data(pts, tris)
area = sum(r["area"] for r in rows)
volume = area * height

if image_preview is not None:
    orig, shown, n_corners = image_preview
    with st.expander("🖼️ Your image and the detected corners", expanded=True):
        a, b = st.columns(2)
        a.image(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), caption="Your image")
        b.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), caption=f"Detected {n_corners} corners")

m1, m2, m3 = st.columns(3)
m1.metric(f"Area ({unit}²)", f"{area:,.2f}")
m2.metric(f"Volume ({unit}³)", f"{volume:,.2f}")
m3.metric("Triangles used", len(rows))

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1️⃣ Matrix", "2️⃣ Triangles", "3️⃣ Area", "4️⃣ Transformation", "5️⃣ Volume"]
)

# ---------------------------------------------------------------- 1 Matrix
with tab1:
    st.markdown('<div class="step-note">Each corner is a row (x, y). Together the corners form a matrix.</div>',
                unsafe_allow_html=True)
    if len(pts) <= 8:
        st.latex(r"P = " + bmatrix(pts))
    st.dataframe(
        pd.DataFrame(np.round(pts, 2), columns=["x", "y"], index=pd.RangeIndex(1, len(pts) + 1, name="Corner")),
        width=300,
    )

# ---------------------------------------------------------------- 2 Triangles
with tab2:
    st.markdown(
        '<div class="step-note">The shape is cut into triangles. For a triangle with corners A, B, C '
        "we take two edge vectors from A: <b>u = B − A</b> and <b>v = C − A</b>.</div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns([1, 1])
    with left:
        st.dataframe(
            pd.DataFrame({
                "Triangle": [f"T{r['n']}" for r in rows],
                "Corners (A, B, C)": [", ".join(str(i + 1) for i in r["idx"]) for r in rows],
                "u = B − A": [f"({fmt(r['u'][0])}, {fmt(r['u'][1])})" for r in rows],
                "v = C − A": [f"({fmt(r['v'][0])}, {fmt(r['v'][1])})" for r in rows],
            }),
            hide_index=True,
        )
    with right:
        fig = plot_triangles(pts, tris)
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------- 3 Area
with tab3:
    st.markdown(
        '<div class="step-note">Put u and v in a 2×2 matrix. |det| is the area of the parallelogram '
        "they span, so the <b>triangle area = ½ |det|</b>.</div>",
        unsafe_allow_html=True,
    )
    for r in rows:
        st.latex(
            rf"T_{{{r['n']}}}:\ " + vmatrix(r["m"]) + rf" = {fmt(r['det']).replace(',', '')}"
            rf"\ \Rightarrow\ \tfrac{{1}}{{2}}\left|{fmt(r['det']).replace(',', '')}\right| = {fmt(r['area']).replace(',', '')}"
        )
    parts = " + ".join(fmt(r["area"]).replace(",", "") for r in rows)
    st.latex(rf"\text{{Total area}} = {parts} = {fmt(area).replace(',', '')}\ \text{{{unit}}}^2")
    st.success(f"Area of the shape = {area:,.2f} {unit}²")

# ---------------------------------------------------------------- 4 Transformation
with tab4:
    st.markdown(
        '<div class="step-note">A 2×2 matrix <b>M</b> moves every corner. The determinant of M tells how '
        "much the area changes: <b>new area = |det(M)| × old area</b>.</div>",
        unsafe_allow_html=True,
    )
    M = transformation_picker("tf")
    if M is None:
        st.info("Choose a transformation above to see its effect.")
    else:
        det_m = np.linalg.det(M)
        new_pts = pts @ M.T
        new_area = total_area(new_pts)
        st.latex(r"M = " + bmatrix(M) + r",\qquad \det(M) = " + vmatrix(M) + rf" = {det_m:.3f}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Original area", f"{area:,.2f}")
        c2.metric("New area (from triangles)", f"{new_area:,.2f}")
        c3.metric("|det(M)| × original", f"{abs(det_m) * area:,.2f}")
        if abs(det_m) < 1e-9:
            st.warning("det(M) = 0: the shape is flattened onto a line, so its area becomes 0.")
        elif det_m < 0:
            st.info("det(M) is negative: the shape is flipped over, but the area changes only by |det(M)|.")
        d1, d2 = st.columns(2)
        d1.metric(f"Volume before ({unit}³)", f"{volume:,.2f}")
        d2.metric(f"Volume after ({unit}³)", f"{new_area * height:,.2f}")
        fig = plot_compare(pts, new_pts)
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------- 5 Volume
with tab5:
    st.markdown(
        '<div class="step-note">Give the shape a height h (set it in the sidebar). Each triangle becomes a '
        "triangular prism. Three vectors u, v and h in 3D make a 3×3 matrix; |det| is the volume of the "
        "box they span, and the prism is <b>half</b> of it.</div>",
        unsafe_allow_html=True,
    )
    st.write(f"Height h = **{height:g} {unit}**")
    vol_total = 0.0
    for r in rows:
        m3 = np.array([[r["u"][0], r["u"][1], 0], [r["v"][0], r["v"][1], 0], [0, 0, height]])
        d3 = np.linalg.det(m3)
        vol_total += abs(d3) / 2
        st.latex(
            rf"T_{{{r['n']}}}:\ " + vmatrix(m3) + rf" = {fmt(d3).replace(',', '')}"
            rf"\ \Rightarrow\ \tfrac{{1}}{{2}}\left|{fmt(d3).replace(',', '')}\right| = {fmt(abs(d3) / 2).replace(',', '')}"
        )
    st.latex(rf"\text{{Total volume}} = {fmt(vol_total).replace(',', '')}\ \text{{{unit}}}^3")
    st.success(f"Volume = {vol_total:,.2f} {unit}³")
