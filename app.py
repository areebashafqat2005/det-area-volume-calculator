"""
Area and Volume Calculator
Run:  streamlit run app.py
"""

import cv2
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

st.set_page_config(page_title="Area and Volume Calculator", page_icon="📐", layout="wide")

PALETTE = ["#6366f1", "#06b6d4", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6"]

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; max-width: 1200px;}
    .hero {background: linear-gradient(120deg,#4f46e5 0%,#7c3aed 45%,#0891b2 100%);
           padding: 1.8rem 2.2rem; border-radius: 20px; color: #fff; margin-bottom: 1.3rem;
           box-shadow: 0 10px 30px rgba(79,70,229,.25);}
    .hero h1 {margin: 0; font-size: 2.2rem; color: #fff; letter-spacing: -.5px;}
    .hero p {margin: .5rem 0 0 0; font-size: 1.05rem; opacity: .93; max-width: 780px;}
    .pill {display:inline-block; background: rgba(255,255,255,.18); padding: .2rem .7rem;
           border-radius: 99px; font-size: .85rem; margin: .8rem .4rem 0 0;}
    .mcard {background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.22);
            border-radius: 16px; padding: 1rem 1.2rem;}
    .mcard .ml {font-size: .85rem; opacity: .7; text-transform: uppercase; letter-spacing: .6px;}
    .mcard .mv {font-size: 2rem; font-weight: 700; line-height: 1.25;}
    .mcard .ms {font-size: .82rem; opacity: .6;}
    .step {display: flex; align-items: center; gap: .7rem; margin: 1.6rem 0 .2rem 0;}
    .badge {background: linear-gradient(135deg,#4f46e5,#7c3aed); color: #fff; width: 2rem; height: 2rem;
            border-radius: 50%; display: flex; align-items: center; justify-content: center; font-weight: 700;}
    .step .t {font-size: 1.45rem; font-weight: 700;}
    .sub {opacity: .75; margin: 0 0 .8rem 2.7rem;}
    .tri-head {border-left: 6px solid; padding-left: .6rem; font-weight: 700; margin-bottom: .2rem;}
    .result {background: linear-gradient(120deg, rgba(79,70,229,.14), rgba(8,145,178,.14));
             border: 1px solid rgba(79,70,229,.35); border-radius: 16px; padding: 1.1rem 1.4rem; margin-top: .6rem;}
    .result b {font-size: 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================ helpers
def fmt(x):
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def latex_det(m):
    rows = r" \\ ".join(" & ".join(fmt(v) for v in row) for row in m)
    return r"\begin{vmatrix} " + rows + r" \end{vmatrix}"


def latex_mat(m):
    rows = r" \\ ".join(" & ".join(fmt(v) for v in row) for row in m)
    return r"\begin{bmatrix} " + rows + r" \end{bmatrix}"


def card(label, value, sub="", color="#4f46e5"):
    return (f'<div class="mcard" style="border-top:4px solid {color}">'
            f'<div class="ml">{label}</div><div class="mv">{value}</div><div class="ms">{sub}</div></div>')


def step(n, title, sub=""):
    st.markdown(f'<div class="step"><div class="badge">{n}</div><div class="t">{title}</div></div>'
                f'<div class="sub">{sub}</div>', unsafe_allow_html=True)


# ============================================================ the core idea
def fan_once(pts, order):
    out = []
    for k in range(1, len(order) - 1):
        i0, i1, i2 = order[0], order[k], order[k + 1]
        u, v = pts[i1] - pts[i0], pts[i2] - pts[i0]
        out.append({"idx": (i0, i1, i2), "u": u, "v": v, "d": np.linalg.det(np.array([u, v]))})
    return out


def fan(pts):
    """Join corner 1 to every other corner. Each triangle gets a 2x2 determinant."""
    n = len(pts)
    rows = fan_once(pts, list(range(n)))
    if sum(r["d"] for r in rows) < 0:                      # corners were clockwise: go the other way
        rows = fan_once(pts, [0] + list(range(n - 1, 0, -1)))
    return rows


def area_of(pts):
    return sum(r["d"] for r in fan(np.asarray(pts, float))) / 2


def is_simple(pts):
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


# ============================================================ image
def find_corners(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if edge.mean() > 127:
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


def sample_picture():
    img = np.full((500, 700, 3), 255, np.uint8)
    poly = np.array([[120, 100], [480, 60], [640, 230], [520, 430], [160, 400]], np.int32)
    cv2.fillPoly(img, [poly], (70, 70, 70))
    return img


# ============================================================ plots
def tidy(ax):
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_triangles(pts, rows):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for k, r in enumerate(rows):
        tri = pts[list(r["idx"])]
        if r["d"] >= 0:
            ax.fill(tri[:, 0], tri[:, 1], facecolor=PALETTE[k % len(PALETTE)], alpha=0.40,
                    edgecolor="#374151", lw=0.8)
        else:
            ax.fill(tri[:, 0], tri[:, 1], facecolor="none", edgecolor="#b91c1c", hatch="//", lw=0.8)
        c = tri.mean(axis=0)
        ax.text(c[0], c[1], f"T{k + 1}", ha="center", va="center", fontsize=10, fontweight="bold")
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], "-", color="#1f2937", lw=2.2)
    ax.scatter(pts[:, 0], pts[:, 1], color="#1f2937", zorder=3)
    for n, (x, y) in enumerate(pts, 1):
        ax.annotate(str(n), (x, y), textcoords="offset points", xytext=(7, 7),
                    fontsize=11, color="#dc2626", fontweight="bold")
    tidy(ax)
    fig.tight_layout()
    return fig


def plot_prism(pts, h):
    fig = plt.figure(figsize=(6, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    n = len(pts)
    bottom = [(x, y, 0) for x, y in pts]
    top = [(x, y, h) for x, y in pts]
    faces = [bottom, top] + [[bottom[i], bottom[(i + 1) % n], top[(i + 1) % n], top[i]] for i in range(n)]
    ax.add_collection3d(Poly3DCollection(faces, facecolors="#6366f1", edgecolors="#312e81", alpha=0.35))
    dx, dy = max(np.ptp(pts[:, 0]), 1e-6), max(np.ptp(pts[:, 1]), 1e-6)
    hh = max(h, 0.02 * max(dx, dy))
    ax.set_xlim(pts[:, 0].min(), pts[:, 0].max())
    ax.set_ylim(pts[:, 1].min(), pts[:, 1].max())
    ax.set_zlim(0, hh)
    ax.set_box_aspect((dx, dy, hh))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("height")
    fig.tight_layout()
    return fig


def plot_compare(old, new):
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for p, name, c in ((old, "Original", "#4f46e5"), (new, "After transformation", "#f59e0b")):
        closed = np.vstack([p, p[0]])
        ax.fill(closed[:, 0], closed[:, 1], color=c, alpha=0.30, label=name)
        ax.plot(closed[:, 0], closed[:, 1], "o-", color=c, lw=2)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.legend()
    tidy(ax)
    fig.tight_layout()
    return fig


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


# ============================================================ hero
st.markdown(
    """
    <div class="hero">
      <h1>📐 Area and Volume Calculator</h1>
      <p>A determinant measures size. A 2×2 determinant gives the area of a parallelogram, and a 3×3
      determinant gives the volume of a parallelepiped. Type a matrix, type corner coordinates, or upload a picture.</p>
      <span class="pill">2×2 determinant → area</span>
      <span class="pill">3×3 determinant → volume</span>
      <span class="pill">det(M) → transformation</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================ sidebar
EXAMPLES = {
    "Choose an example…": None,
    "Rectangle": "0, 0\n20, 0\n20, 10\n0, 10",
    "Triangle": "0, 0\n4, 0\n0, 3",
    "Land plot": "0, 0\n40, 0\n50, 30\n10, 35",
    "L-shape": "0, 0\n40, 0\n40, 15\n20, 15\n20, 30\n0, 30",
}
st.session_state.setdefault("corners_text", EXAMPLES["Land plot"])


def load_example():
    text = EXAMPLES[st.session_state["example"]]
    if text:
        st.session_state["corners_text"] = text


st.sidebar.title("⚙️ Settings")
mode = st.sidebar.radio("Input method", ["🧮 Matrix (2×2 or 3×3)", "✏️ Coordinates", "🖼️ Image"])
is_matrix = mode.startswith("🧮")
unit = st.sidebar.selectbox("Unit", ["m", "cm", "ft", "units"])
height = 0.0 if is_matrix else st.sidebar.number_input(f"Height for volume ({unit})", min_value=0.0, value=10.0)
st.sidebar.markdown("---")

pts = None
preview = None
if is_matrix:
    size = st.sidebar.radio("Matrix size", ["2×2  →  area", "3×3  →  volume"])
    st.sidebar.caption("Each row of the matrix is one vector.")
elif mode.startswith("✏️"):
    st.sidebar.selectbox("Quick examples", list(EXAMPLES), key="example", on_change=load_example)
    st.sidebar.caption("One corner per line as x, y, going around the shape in order.")
    text = st.sidebar.text_area("Corners", key="corners_text", height=170)
    try:
        raw = [[float(v) for v in ln.replace(",", " ").split()[:2]] for ln in text.splitlines() if ln.strip()]
        if len(raw) >= 3 and all(len(r) == 2 for r in raw):
            pts = np.array(raw)
        else:
            st.sidebar.warning("A shape needs **at least 3 corners**: 1 point is a dot and 2 points are only a line, so the area is 0. To use a 2×2 matrix, choose **Matrix** mode.")
    except ValueError:
        st.sidebar.error("Each line must look like: 12.5, 30")
else:
    st.sidebar.caption("Top-down picture, one filled shape, plain background (dark on white is best).")
    use_sample = st.sidebar.checkbox("Use the built-in sample picture")
    file = st.sidebar.file_uploader("Upload image", type=["png", "jpg", "jpeg"])
    width = st.sidebar.number_input(f"Real width of the whole picture ({unit})", min_value=0.001, value=100.0)
    img = None
    if use_sample:
        img = sample_picture()
    elif file is not None:
        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.sidebar.error("Could not read that image.")
    if img is not None:
        try:
            corners = find_corners(img)
            if len(corners) < 3:
                st.sidebar.error("Fewer than 3 corners found. Try a clearer picture.")
            else:
                scale = width / img.shape[1]
                pts = np.column_stack([corners[:, 0] * scale, (img.shape[0] - corners[:, 1]) * scale])
                preview = (img, draw_on_image(img, corners), len(corners))
        except ValueError as e:
            st.sidebar.error(str(e))

# ============================================================ matrix mode
def plot_parallelogram(u, v):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    o = np.zeros(2)
    quad = np.array([o, u, u + v, v])
    ax.fill(quad[:, 0], quad[:, 1], color="#6366f1", alpha=0.25, label="Parallelogram")
    tri = np.array([o, u, v])
    ax.fill(tri[:, 0], tri[:, 1], color="#f59e0b", alpha=0.40, label="Triangle (half)")
    closed = np.vstack([quad, quad[0]])
    ax.plot(closed[:, 0], closed[:, 1], color="#312e81", lw=1.5)
    for vec, name, c in ((u, "u", "#dc2626"), (v, "v", "#059669")):
        ax.annotate("", xy=vec, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2.5))
        ax.text(vec[0], vec[1], f"  {name}", color=c, fontsize=13, fontweight="bold")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.legend()
    tidy(ax)
    fig.tight_layout()
    return fig


def plot_box(u, v, w):
    fig = plt.figure(figsize=(5.8, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    o = np.zeros(3)
    P = {"o": o, "u": u, "v": v, "w": w, "uv": u + v, "uw": u + w, "vw": v + w, "uvw": u + v + w}
    faces = [[P["o"], P["u"], P["uv"], P["v"]], [P["w"], P["uw"], P["uvw"], P["vw"]],
             [P["o"], P["u"], P["uw"], P["w"]], [P["v"], P["uv"], P["uvw"], P["vw"]],
             [P["o"], P["v"], P["vw"], P["w"]], [P["u"], P["uv"], P["uvw"], P["uw"]]]
    ax.add_collection3d(Poly3DCollection(faces, facecolors="#6366f1", edgecolors="#312e81", alpha=0.25))
    for vec, name, c in ((u, "u", "#dc2626"), (v, "v", "#059669"), (w, "w", "#d97706")):
        ax.plot([0, vec[0]], [0, vec[1]], [0, vec[2]], color=c, lw=3)
        ax.text(vec[0], vec[1], vec[2], f" {name}", color=c, fontsize=13, fontweight="bold")
    allp = np.array(list(P.values()))
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    big = max((hi - lo).max(), 1e-6)
    span = np.maximum(hi - lo, 0.05 * big)
    ax.set_xlim(lo[0], lo[0] + span[0])
    ax.set_ylim(lo[1], lo[1] + span[1])
    ax.set_zlim(lo[2], lo[2] + span[2])
    ax.set_box_aspect(span)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    fig.tight_layout()
    return fig


def p(x):
    return f"({fmt(x)})"


if is_matrix:
    n = 2 if size.startswith("2") else 3
    names = ["u", "v", "w"][:n]
    defaults = [[3, 0], [1, 2]] if n == 2 else [[2, 0, 0], [0, 3, 0], [1, 1, 4]]

    step(1, "Type your matrix",
         "Each row is one vector. Two vectors make a parallelogram, three vectors make a parallelepiped (a slanted box).")
    box, _ = st.columns([1.4, 1])
    vals = []
    with box:
        for i in range(n):
            cols = st.columns([0.4] + [1] * n)
            cols[0].markdown(f"### {names[i]}")
            vals.append([cols[j + 1].number_input(f"{names[i]} component {j + 1}", value=float(defaults[i][j]),
                                                   key=f"m{n}_{i}{j}", label_visibility="collapsed")
                         for j in range(n)])
    M = np.array(vals, float)
    det = np.linalg.det(M)

    c1, c2, c3 = st.columns(3)
    c1.markdown(card("Determinant", fmt(det), "signed value", "#4f46e5"), unsafe_allow_html=True)
    if n == 2:
        c2.markdown(card("Parallelogram area", fmt(abs(det)), f"{unit}² = |det|", "#0891b2"), unsafe_allow_html=True)
        c3.markdown(card("Triangle area", fmt(abs(det) / 2), f"{unit}² = ½ |det|", "#f59e0b"), unsafe_allow_html=True)
    else:
        c2.markdown(card("Parallelepiped volume", fmt(abs(det)), f"{unit}³ = |det|", "#0891b2"), unsafe_allow_html=True)

    step(2, "Find the determinant", "")
    st.latex(r"A = " + latex_mat(M) + r"\quad\Rightarrow\quad \det(A) = " + latex_det(M))
    if n == 2:
        a, b, c, d = M[0, 0], M[0, 1], M[1, 0], M[1, 1]
        st.latex(r"\det = a\,d - b\,c = " + f"{p(a)}{p(d)} - {p(b)}{p(c)} = {fmt(a * d)} - {p(b * c)} = {fmt(a * d - b * c)}")
    else:
        a, b, c = M[0]; d, e, f = M[1]; g, h, i = M[2]
        m1, m2, m3 = e * i - f * h, d * i - f * g, d * h - e * g
        st.latex(r"\det = " + f"{p(a)}" + latex_det([[e, f], [h, i]]) + f" - {p(b)}" + latex_det([[d, f], [g, i]])
                 + f" + {p(c)}" + latex_det([[d, e], [g, h]]))
        st.latex(rf"= {p(a)}{p(m1)} - {p(b)}{p(m2)} + {p(c)}{p(m3)} = {fmt(a * m1)} - {p(b * m2)} + {p(c * m3)}"
                 rf" = {fmt(a * m1 - b * m2 + c * m3)}")
        st.caption("Expanded along the first row. Each small determinant is 2×2.")

    step(3, "What it means",
         "|det| is the size of the shape the vectors make." if n == 2 else "|det| is the volume of the slanted box the vectors make.")
    left, right = st.columns([1, 1.2])
    with left:
        if n == 2:
            st.markdown(f"- Parallelogram area = |det| = **{fmt(abs(det))} {unit}²**\n"
                        f"- A triangle is half of it: ½ × {fmt(abs(det))} = **{fmt(abs(det) / 2)} {unit}²**")
            st.info("A 2×2 matrix is the same as a **triangle with 3 corners**: (0, 0), u and v. "
                    "That is why a shape needs at least 3 corners.")
        else:
            st.markdown(f"- Parallelepiped volume = |det| = **{fmt(abs(det))} {unit}³**")
        if abs(det) < 1e-9:
            st.error("det = 0: the vectors are dependent. " +
                     ("The parallelogram collapses to a line, so the area is 0." if n == 2
                      else "The box collapses flat into a plane, so the volume is 0."))
    with right:
        show(plot_parallelogram(M[0], M[1]) if n == 2 else plot_box(M[0], M[1], M[2]))

    st.markdown("---")
    st.caption("Linear algebra project · determinants as area and volume · built with Python, NumPy, OpenCV and Streamlit")
    st.stop()


# ============================================================ landing
if pts is None:
    c1, c2, c3 = st.columns(3)
    with c1.container(border=True):
        st.markdown("### 1️⃣ Give a shape")
        st.write("Type corner coordinates, pick a quick example, or upload a picture.")
    with c2.container(border=True):
        st.markdown("### 2️⃣ Watch the determinants")
        st.write("Each triangle is solved with a 2×2 determinant, step by step.")
    with c3.container(border=True):
        st.markdown("### 3️⃣ Get area & volume")
        st.write("See the 3D shape and try transformations to see how det(M) changes the area.")
    st.info("👈 Start in the sidebar. In Image mode you can tick **Use the built-in sample picture**.")
    st.stop()

# ============================================================ computation
if not is_simple(pts):
    st.warning("⚠️ The edges of this shape cross each other, so its area is not well defined. "
               "List the corners in order around the outline.")
rows = fan(pts)
area = sum(r["d"] for r in rows) / 2
volume = area * height

if preview is not None:
    with st.expander("🖼️ Your picture and the corners found", expanded=True):
        a, b = st.columns(2)
        a.image(cv2.cvtColor(preview[0], cv2.COLOR_BGR2RGB), caption="Your picture")
        b.image(cv2.cvtColor(preview[1], cv2.COLOR_BGR2RGB), caption=f"{preview[2]} corners found")

m1, m2, m3, m4 = st.columns(4)
m1.markdown(card(f"Area", f"{area:,.2f}", f"{unit}²", "#4f46e5"), unsafe_allow_html=True)
m2.markdown(card("Volume", f"{volume:,.2f}", f"{unit}³ (height {height:g})", "#0891b2"), unsafe_allow_html=True)
m3.markdown(card("Corners", len(pts), "rows in the matrix", "#f59e0b"), unsafe_allow_html=True)
m4.markdown(card("Triangles", len(rows), "2×2 determinants", "#10b981"), unsafe_allow_html=True)

# ============================================================ step 1
step(1, "Corners as a matrix", "Each row is one corner (x, y). The matrix only stores the points.")
left, right = st.columns([1, 1.3])
with left:
    if len(pts) <= 8:
        st.latex(r"P = " + latex_mat(pts))
    st.dataframe(pd.DataFrame(np.round(pts, 2), columns=["x", "y"],
                              index=pd.RangeIndex(1, len(pts) + 1, name="Corner")), width=260)
with right:
    show(plot_triangles(pts, rows))
    st.caption("Dashed hatching = a triangle that is counted backwards (the shape bends inwards)."
               if any(r["d"] < 0 for r in rows) else "Each colour is one triangle, all starting at corner 1.")

# ============================================================ step 2
step(2, "Determinant of each triangle",
     "u = vector from corner 1 to the next corner, v = vector from corner 1 to the one after. "
     "Put u and v in a 2×2 matrix and take its determinant.")
for start in range(0, len(rows), 3):
    cols = st.columns(3)
    for off, r in enumerate(rows[start:start + 3]):
        k = start + off + 1
        with cols[off].container(border=True):
            color = PALETTE[(k - 1) % len(PALETTE)]
            corners_txt = ", ".join(str(i + 1) for i in r["idx"])
            st.markdown(f'<div class="tri-head" style="border-color:{color}">Triangle {k}'
                        f' <span style="font-weight:400;opacity:.6">(corners {corners_txt})</span></div>',
                        unsafe_allow_html=True)
            st.caption(f"u = ({fmt(r['u'][0])}, {fmt(r['u'][1])})    v = ({fmt(r['v'][0])}, {fmt(r['v'][1])})")
            st.latex(latex_det([r["u"], r["v"]]) + rf" = {fmt(r['d'])}")
            st.markdown(f"½ × det = **{fmt(r['d'] / 2)}**")

# ============================================================ step 3
step(3, "Add them up to get the area", "Area = ½ × (sum of all the determinants)")
parts = " + ".join(fmt(r["d"]) for r in rows).replace("+ -", "- ")
st.latex(rf"\text{{Area}} = \tfrac{{1}}{{2}}\,({parts}) = {fmt(area)}\ \text{{{unit}}}^2")
st.markdown(f'<div class="result">Area of the shape = <b>{area:,.2f} {unit}²</b></div>', unsafe_allow_html=True)

# ============================================================ step 4
step(4, "Volume", f"Give the shape a height of {height:g} {unit}. It becomes a prism. We find the volume in two ways and compare.")
left, right = st.columns([1.2, 1])
with left:
    show(plot_prism(pts, height))
with right:
    st.markdown("**Way 1: formula**")
    st.latex(rf"\text{{Volume}} = \text{{area}} \times \text{{height}} = {fmt(area)} \times {height:g} = {fmt(volume)}\ \text{{{unit}}}^3")
    st.markdown("**Way 2: a 3×3 determinant for each triangle**")
    st.write("Row 1 is u, row 2 is v, row 3 is the height vector (0, 0, h). "
             "The box they make has volume |det|, and the triangular prism is half of that box.")

prism_data = []
for r in rows:
    m3 = [[r["u"][0], r["u"][1], 0], [r["v"][0], r["v"][1], 0], [0, 0, height]]
    prism_data.append((m3, np.linalg.det(np.array(m3, float))))

for start in range(0, len(rows), 3):
    cols = st.columns(3)
    for off, (m3, d3) in enumerate(prism_data[start:start + 3]):
        k = start + off + 1
        with cols[off].container(border=True):
            color = PALETTE[(k - 1) % len(PALETTE)]
            st.markdown(f'<div class="tri-head" style="border-color:{color}">Triangle {k}</div>',
                        unsafe_allow_html=True)
            st.latex(latex_det(m3) + rf" = {fmt(d3)}")
            st.markdown(f"½ × det = **{fmt(d3 / 2)}**")

prisms = [d3 / 2 for _, d3 in prism_data]
total3 = sum(prisms)
parts = " + ".join(fmt(p) for p in prisms).replace("+ -", "- ")
st.latex(rf"\text{{Sum of the prisms}} = {parts} = {fmt(total3)}\ \text{{{unit}}}^3")
if any(p < 0 for p in prisms) and any(p > 0 for p in prisms):
    st.caption("A negative prism means that triangle bends inwards, so it is subtracted. The total is still correct.")
v1, v2 = st.columns(2)
v1.markdown(card("Way 1: area × height", f"{volume:,.2f}", f"{unit}³", "#0891b2"), unsafe_allow_html=True)
v2.markdown(card("Way 2: 3×3 determinants", f"{total3:,.2f}", f"{unit}³", "#4f46e5"), unsafe_allow_html=True)
st.write("")
if abs(total3 - volume) <= 1e-6 * max(1.0, abs(volume)):
    st.success(f"Both volumes are the same: {volume:,.2f} {unit}³ ✔")
else:
    st.error("The two volumes differ. Check that the corners are in order around the shape.")

# ============================================================ step 5
step(5, "Transformation (optional)", "A 2×2 matrix M moves every corner. New area = |det(M)| × old area.")
kind = st.selectbox("Choose a transformation", ["None", "Rotate", "Reflect"])
M = None
if kind == "Rotate":
    t = np.radians(st.slider("Angle (degrees)", 0, 360, 45))
    M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
elif kind == "Reflect":
    M = (np.array([[1, 0], [0, -1]]) if st.radio("Reflect across", ["x-axis", "y-axis"], horizontal=True) == "x-axis"
         else np.array([[-1, 0], [0, 1]]))

if M is not None:
    new_pts = pts @ M.T
    det_m = np.linalg.det(M)
    new_area = area_of(new_pts)
    left, right = st.columns([1, 1.2])
    with left:
        st.latex(r"M = " + latex_mat(M))
        st.latex(r"\det(M) = " + latex_det(M) + rf" = {det_m:.3f}")
        st.markdown(card("Old area", f"{area:,.2f}", unit + "²", "#4f46e5"), unsafe_allow_html=True)
        st.markdown(card("New area", f"{new_area:,.2f}", f"= |det(M)| × old = {abs(det_m):.3f} × {area:,.2f}", "#f59e0b"),
                    unsafe_allow_html=True)
        st.write("")
        if abs(det_m) < 1e-9:
            st.error("det(M) = 0: the shape is flattened onto a line, so the area becomes 0.")
        elif det_m < 0:
            st.warning("det(M) is negative: the shape is flipped over. The area still changes by |det(M)|.")
        elif abs(det_m - 1) < 1e-9:
            st.success("det(M) = 1: the shape moves or turns, but its area stays the same.")
        else:
            st.info(f"The area is multiplied by {abs(det_m):.3f}.")
    with right:
        show(plot_compare(pts, new_pts))

st.markdown("---")
st.caption("Linear algebra project · determinants as area and volume · built with Python, NumPy, OpenCV and Streamlit")
