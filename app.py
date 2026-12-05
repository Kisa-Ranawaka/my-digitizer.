#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NE111 Term Project - Plot Digitizer (Streamlit)

Workflow
--------
1. Upload an image of a plot (png, jpg, gif, tif/tiff, bmp, webp; colour or greyscale).
2. Click three calibration points on the image (origin, a point on the x-axis, a point
   on the y-axis) and type in their true data values.  Because the calibration uses an
   affine transform built from these three points, scans that are rotated (or slightly
   skewed) are handled automatically.
3. Click on the data points.  Each dataset has its own colour.
4. Edit/delete points in the live table, then download everything as a CSV file.

Run locally with:   streamlit run app.py
"""

import csv
import io

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")

# (hex colour used on the image, emoji of the same colour used in the menus)
PALETTE = [
    ("#e41a1c", "🔴"),
    ("#1f77b4", "🔵"),
    ("#2ca02c", "🟢"),
    ("#ff7f00", "🟠"),
    ("#9467bd", "🟣"),
    ("#8c564b", "🟤"),
    ("#f2d600", "🟡"),
    ("#000000", "⚫"),
]
CALIB_COLOR = "#ff00ff"
CALIB_NAMES = [
    "Point 1 – the ORIGIN (e.g. lower-left corner of the axes)",
    "Point 2 – any point on the X-axis",
    "Point 3 – any point on the Y-axis",
]
FILE_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]

ss = st.session_state


# ----------------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------------
def load_image(data: bytes) -> Image.Image:
    """Open an uploaded file and return an 8-bit RGB image (handles greyscale,
    16-bit TIFFs, palette/transparent GIFs and PNGs, CMYK, EXIF rotation...)."""
    im = Image.open(io.BytesIO(data))
    im.seek(0)  # first frame / page of GIF and multi-page TIFF
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass

    if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(im).astype(float)
        lo, hi = np.nanmin(arr), np.nanmax(arr)
        arr = (arr - lo) / (hi - lo if hi > lo else 1.0) * 255.0
        im = Image.fromarray(arr.astype("uint8"), mode="L")

    if im.mode in ("P", "PA", "LA", "RGBA") or "transparency" in im.info:
        im = im.convert("RGBA")
        background = Image.new("RGBA", im.size, (255, 255, 255, 255))
        background.alpha_composite(im)
        im = background

    return im.convert("RGB")


# ----------------------------------------------------------------------------
# Calibration maths
# ----------------------------------------------------------------------------
def build_transform(calib, vals, xlog, ylog):
    """Return (to_data, to_pixel, error).

    calib : [(px, py)] * 3  -> origin, point on x-axis, point on y-axis (image pixels)
    vals  : (x0, y0, x1, y1) -> data values.  Point 1 = (x0, y0); Point 2 has x = x1
                                 (and y = y0); Point 3 has y = y1 (and x = x0).

    The map is affine in (possibly log-transformed) data space, so any rotation or
    shear of the scanned image is absorbed by the calibration.
    """
    x0, y0, x1, y1 = vals
    if xlog and (x0 <= 0 or x1 <= 0):
        return None, None, "A logarithmic x-axis needs positive x values for the calibration points."
    if ylog and (y0 <= 0 or y1 <= 0):
        return None, None, "A logarithmic y-axis needs positive y values for the calibration points."

    fx = (lambda v: np.log10(v)) if xlog else (lambda v: float(v))
    fy = (lambda v: np.log10(v)) if ylog else (lambda v: float(v))
    u0, u1 = fx(x0), fx(x1)
    v0, v1 = fy(y0), fy(y1)
    if u1 == u0:
        return None, None, "Point 2 must have a different x value than Point 1."
    if v1 == v0:
        return None, None, "Point 3 must have a different y value than Point 1."

    O = np.array(calib[0], dtype=float)
    P2 = np.array(calib[1], dtype=float)
    P3 = np.array(calib[2], dtype=float)
    M = np.column_stack((P2 - O, P3 - O))
    if abs(np.linalg.det(M)) < 1e-6:
        return None, None, ("The three calibration points are in a straight line or on top of "
                            "each other. Reset the calibration and click them again.")
    Minv = np.linalg.inv(M)

    def to_data(px, py):
        a, b = Minv @ (np.array([px, py], dtype=float) - O)
        u = u0 + a * (u1 - u0)
        v = v0 + b * (v1 - v0)
        with np.errstate(all="ignore"):
            x = float(np.power(10.0, u)) if xlog else float(u)
            y = float(np.power(10.0, v)) if ylog else float(v)
        return x, y

    def to_pixel(x, y):
        a = (fx(x) - u0) / (u1 - u0)
        b = (fy(y) - v0) / (v1 - v0)
        p = O + a * (P2 - O) + b * (P3 - O)
        return float(p[0]), float(p[1])

    return to_data, to_pixel, None


def fmt(v):
    return f"{v:.8g}"


def build_csv(datasets, to_data, xlabel, ylabel):
    """CSV text: row 1 = dataset names, row 2 = axis labels, then x,y pairs."""
    cols = [(ds["name"].strip() or f"Dataset {ds['id']}", [to_data(*p) for p in ds["pts"]])
            for ds in datasets if ds["pts"]]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([c for name, _ in cols for c in (name, "")])
    w.writerow([xlabel, ylabel] * len(cols))
    nrows = max((len(p) for _, p in cols), default=0)
    for r in range(nrows):
        row = []
        for _, pts in cols:
            row += [fmt(pts[r][0]), fmt(pts[r][1])] if r < len(pts) else ["", ""]
        w.writerow(row)
    return out.getvalue()


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def get_font(size=18):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_view(img, box, disp_w, calib, datasets):
    """Crop the image to `box`, resize to disp_w wide and draw all markers."""
    x0, y0, x1, y1 = box
    crop = img.crop(box)
    cw, ch = x1 - x0, y1 - y0
    scale = disp_w / cw
    disp_h = max(1, int(round(ch * scale)))
    view = crop.resize((disp_w, disp_h), Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(view)
    font = get_font(18)

    def to_disp(px, py):
        return (px - x0) * scale, (py - y0) * scale

    # data points
    r = 5
    for ds in datasets:
        for (px, py) in ds["pts"]:
            dx, dy = to_disp(px, py)
            if -r <= dx <= disp_w + r and -r <= dy <= disp_h + r:
                draw.ellipse([dx - r - 1, dy - r - 1, dx + r + 1, dy + r + 1], fill="white")
                draw.ellipse([dx - r, dy - r, dx + r, dy + r], fill=ds["color"])

    # calibration crosses
    for i, (px, py) in enumerate(calib):
        dx, dy = to_disp(px, py)
        L = 12
        for colour, width in (("white", 5), (CALIB_COLOR, 2)):
            draw.line([dx - L, dy, dx + L, dy], fill=colour, width=width)
            draw.line([dx, dy - L, dx, dy + L], fill=colour, width=width)
        draw.text((dx + 8, dy + 6), str(i + 1), fill=CALIB_COLOR, font=font,
                  stroke_width=2, stroke_fill="white")
    return view


# ----------------------------------------------------------------------------
# State handling
# ----------------------------------------------------------------------------
def init_state():
    defaults = {"datasets": [], "next_id": 1, "active": None, "calib": [],
                "last_click": None, "image_key": None, "image_gen": 0, "img": None}
    for k, v in defaults.items():
        if k not in ss:
            ss[k] = v


def add_dataset():
    i = ss.next_id
    ss.next_id += 1
    colour, emoji = PALETTE[(i - 1) % len(PALETTE)]
    ss.datasets.append({"id": i, "name": f"Dataset {i}", "color": colour,
                        "emoji": emoji, "pts": [], "ver": 0})
    ss.active = i


def delete_dataset(ds_id):
    ss.datasets = [d for d in ss.datasets if d["id"] != ds_id]


def active_dataset():
    for d in ss.datasets:
        if d["id"] == ss.active:
            return d
    return None


def undo_last():
    if len(ss.calib) < 3:
        if ss.calib:
            ss.calib.pop()
    else:
        ds = active_dataset()
        if ds and ds["pts"]:
            ds["pts"].pop()
            ds["ver"] += 1


def reset_calibration():
    ss.calib = []
    ss.last_click = None


def label_of(ds):
    return f"{ds['emoji']} {ds['name'].strip() or 'Dataset ' + str(ds['id'])}"


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
init_state()
if not ss.datasets:
    add_dataset()

with st.sidebar:
    st.title("📈 Plot Digitizer")

    st.header("1 · Image")
    upload = st.file_uploader("Upload a picture of a plot", type=FILE_TYPES,
                              help="PNG, JPG, GIF, TIFF (also BMP / WebP). Colour or greyscale.")
    if upload is not None:
        key = (upload.name, upload.size)
        if key != ss.image_key:
            try:
                ss.img = load_image(upload.getvalue())
                ss.image_key = key
                ss.image_gen += 1
                ss.calib = []
                ss.last_click = None
                for d in ss.datasets:
                    d["pts"] = []
                    d["ver"] += 1
            except Exception as e:  # noqa: BLE001
                ss.img = None
                ss.image_key = None
                st.error(f"Could not read that image: {e}")
    else:
        ss.img = None
        ss.image_key = None

    st.header("2 · Axes")
    xlabel = st.text_input("x-axis label", value="x", key="xlabel")
    xscale = st.radio("x-axis scale", ["Linear", "Logarithmic"], horizontal=True, key="xscale")
    ylabel = st.text_input("y-axis label", value="y", key="ylabel")
    yscale = st.radio("y-axis scale", ["Linear", "Logarithmic"], horizontal=True, key="yscale")
    xlog, ylog = xscale == "Logarithmic", yscale == "Logarithmic"

    st.header("3 · Datasets")
    for ds in list(ss.datasets):
        c0, c1, c2 = st.columns([1, 5, 2], vertical_alignment="center")
        c0.markdown(ds["emoji"])
        ds["name"] = c1.text_input(f"Name of dataset {ds['id']}", value=ds["name"],
                                   key=f"name_{ds['id']}", label_visibility="collapsed")
        c2.button(":material/delete:", key=f"del_{ds['id']}", help="Delete this dataset",
                  on_click=delete_dataset, args=(ds["id"],))

    st.button("➕ Add dataset", on_click=add_dataset, use_container_width=True)

    ids = [d["id"] for d in ss.datasets]
    if not ids:
        add_dataset()
        ids = [d["id"] for d in ss.datasets]
    if ss.active not in ids:
        ss.active = ids[-1]
    by_id = {d["id"]: d for d in ss.datasets}
    st.radio("Clicked points go to:", ids, format_func=lambda i: label_of(by_id[i]), key="active")

    with st.expander("Display settings"):
        disp_w = st.slider("Image width (pixels)", 400, 1600, 900, 50)

# ---- main area -------------------------------------------------------------
if ss.img is None:
    st.title("📈 Plot Digitizer")
    st.markdown(
        """
Extract x-y data from a picture of a graph.

1. **Upload** an image of your plot in the sidebar.
2. **Calibrate:** click the *origin*, a point on the *x-axis* and a point on the *y-axis*, then type in the
   real values of those points. (Works for linear, log and semi-log axes, and for scans that are a bit crooked.)
3. **Digitize:** click on the data points. Use the sidebar to add more datasets or rename them.
4. **Download** the result as a CSV file.
        """
    )
    st.stop()

img = ss.img
W, H = img.size
ds_active = active_dataset()
calibrated = len(ss.calib) == 3

# status banner
if not calibrated:
    n = len(ss.calib)
    st.info(f"**Step 1 – Calibration ({n}/3).** Click on the image: **{CALIB_NAMES[n]}**. "
            f"Then enter the true values of the three points below.")
else:
    st.success(f"**Step 2 – Digitizing.** Click on the image to add points to "
               f"**{label_of(ds_active)}**. Switch dataset in the sidebar.")

# calibration values
with st.expander("Calibration values – the real (data) coordinates of your three points",
                 expanded=not calibrated):
    st.caption("Point 2 is assumed to share Point 1's y value, and Point 3 to share Point 1's x value. "
               "On a log axis use positive numbers (e.g. 1 and 100).")
    cc = st.columns(3)
    x0 = cc[0].number_input("Point 1: x value", value=0.0, format="%g", key="cal_x0")
    y0 = cc[0].number_input("Point 1: y value", value=0.0, format="%g", key="cal_y0")
    x1 = cc[1].number_input("Point 2: x value", value=1.0, format="%g", key="cal_x1")
    y1 = cc[2].number_input("Point 3: y value", value=1.0, format="%g", key="cal_y1")

to_data = to_pixel = None
calib_error = None
if calibrated:
    to_data, to_pixel, calib_error = build_transform(ss.calib, (x0, y0, x1, y1), xlog, ylog)
    if calib_error:
        st.error(calib_error)

# toolbar + zoom
tb = st.columns([1.2, 1.5, 2, 2, 2], vertical_alignment="bottom")
tb[0].button("↩️ Undo point", on_click=undo_last, use_container_width=True,
             help="Removes the last point of the active dataset (or the last calibration point while calibrating).")
tb[1].button("🎯 Redo calibration", on_click=reset_calibration, use_container_width=True,
             help="Clear the three calibration points. Your digitized points are kept and "
                  "re-evaluated with the new calibration.")
zoom = tb[2].slider("🔍 Zoom", 1.0, 10.0, 1.0, 0.25, format="%.2fx")
pan_x = tb[3].slider("Pan ← →", 0.0, 100.0, 50.0, 0.5, disabled=zoom <= 1.0)
pan_y = tb[4].slider("Pan ↑ ↓", 0.0, 100.0, 50.0, 0.5, disabled=zoom <= 1.0)

cw = max(1, int(round(W / zoom)))
ch = max(1, int(round(H / zoom)))
bx0 = int(round((W - cw) * pan_x / 100.0))
by0 = int(round((H - ch) * pan_y / 100.0))
box = (bx0, by0, bx0 + cw, by0 + ch)

view = render_view(img, box, disp_w, ss.calib, ss.datasets)
click = streamlit_image_coordinates(view, key=f"img_{ss.image_gen}")

if click is not None:
    sig = (click.get("x"), click.get("y"), click.get("unix_time"))
    if sig != ss.last_click:
        ss.last_click = sig
        shown_w = click.get("width") or view.width
        shown_h = click.get("height") or view.height
        ox = bx0 + click["x"] * cw / shown_w
        oy = by0 + click["y"] * ch / shown_h
        if len(ss.calib) < 3:
            ss.calib.append((ox, oy))
        elif ds_active is not None:
            ds_active["pts"].append((ox, oy))
            ds_active["ver"] += 1
        st.rerun()

# ---- tables + download -----------------------------------------------------
st.subheader("Digitized data")
total_pts = sum(len(d["pts"]) for d in ss.datasets)

if not calibrated:
    st.caption("Finish the calibration to see data values here.")
elif calib_error:
    st.caption("Fix the calibration to see data values here.")
else:
    st.caption("The table updates live. Edit an x or y value to move the marker on the image, "
               "or tick **delete** to remove a point.")
    for ds in list(ss.datasets):
        n = len(ds["pts"])
        with st.expander(f"{label_of(ds)} — {n} point{'s' if n != 1 else ''}",
                         expanded=(ds["id"] == ss.active)):
            if n == 0:
                st.caption("No points yet. Click on the image to add some.")
                continue
            data = [to_data(*p) for p in ds["pts"]]
            xs = np.array([d[0] for d in data])
            ys = np.array([d[1] for d in data])
            df = pd.DataFrame({"x": xs, "y": ys, "delete": False}, index=range(1, n + 1))
            edited = st.data_editor(
                df, key=f"ed_{ds['id']}_{ds['ver']}", use_container_width=True,
                column_config={
                    "x": st.column_config.NumberColumn(xlabel or "x", format="%.6g"),
                    "y": st.column_config.NumberColumn(ylabel or "y", format="%.6g"),
                    "delete": st.column_config.CheckboxColumn("delete"),
                },
            )
            ex = edited["x"].to_numpy(dtype=float)
            ey = edited["y"].to_numpy(dtype=float)
            edel = edited["delete"].to_numpy(dtype=bool)
            changed = False
            if edel.any():
                ds["pts"] = [p for p, d in zip(ds["pts"], edel) if not d]
                changed = True
            else:
                for i in range(n):
                    same = (np.isclose(ex[i], xs[i], rtol=1e-9, atol=0) and
                            np.isclose(ey[i], ys[i], rtol=1e-9, atol=0))
                    if same:
                        continue
                    changed = True
                    ok = np.isfinite(ex[i]) and np.isfinite(ey[i])
                    ok = ok and (not xlog or ex[i] > 0) and (not ylog or ey[i] > 0)
                    if ok:
                        ds["pts"][i] = to_pixel(ex[i], ey[i])
            if changed:
                ds["ver"] += 1
                st.rerun()

can_download = calibrated and not calib_error and total_pts > 0
csv_text = build_csv(ss.datasets, to_data, xlabel, ylabel) if can_download else ""
st.download_button("⬇️ Download CSV", data=csv_text, file_name="digitized_data.csv",
                   mime="text/csv", disabled=not can_download, type="primary",
                   help="Row 1: dataset names · Row 2: axis labels · then the x, y values.")
if not can_download:
    st.caption("The download button is enabled once the image is calibrated and at least one point is placed.")

