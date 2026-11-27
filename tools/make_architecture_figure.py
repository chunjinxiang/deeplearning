"""Draw the CourtVision architecture figure as editable PowerPoint shapes.

Top row: the whole pipeline, from a video frame to the dashboard. Bottom: the three model stages (A shooting,
B pose, C court) with the data shapes that flow through them. Every number is taken from the code it describes:
courtvision/trajectory_classifier.py, courtvision/trajectory_cnn.py, courtvision/pose/live.py,
courtvision/pose/deep_last.py, courtvision/pose/motionbert.py, app/live/court.py and
courtvision/court_registration_v2/.

Needs python-pptx and Pillow (not part of the app environments). The PNG is exported separately:
    python tools/make_architecture_figure.py
    soffice --headless --convert-to pdf docs/figures/architecture/courtvision_architecture.pptx
    pdftoppm -png -r 120 -singlefile courtvision_architecture.pdf docs/figures/architecture/courtvision_architecture
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures/architecture"
FRAME = ROOT / "docs/figures/new_visit_paired_cameras.png"
HEATMAP = ROOT / "docs/figures/recorded_court_heatmap.png"

RED = RGBColor(0xEA, 0x1D, 0x24)
RED_LIGHT = RGBColor(0xFD, 0xE3, 0xE4)
DARK = RGBColor(0x1F, 0x23, 0x28)
GREY = RGBColor(0x5A, 0x60, 0x69)
MID = RGBColor(0x9A, 0xA0, 0xA8)
LIGHT = RGBColor(0xF1, 0xF2, 0xF4)
LINE = RGBColor(0xC9, 0xCD, 0xD3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BLUE = RGBColor(0x3B, 0x6E, 0xA8)
BLUE_LIGHT = RGBColor(0xDC, 0xE8, 0xF5)
FONT = "Arial"
STAGE_COLOURS = {"A": RED, "B": BLUE, "C": RGBColor(0x2E, 0x8B, 0x57)}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(20), Inches(11.6)
s = prs.slides.add_slide(prs.slide_layouts[6])


def text(x, y, w, h, runs_or_paras, size=12, color=DARK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """A text box. ``runs_or_paras``: a string, or a list of paragraphs, each a string or a list of (text, fmt)."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    fill_frame(tb.text_frame, runs_or_paras, size, color, bold, align, anchor, margin=0)
    return tb


def fill_frame(tf, runs_or_paras, size, color, bold, align, anchor, margin=0.05):
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    paras = [runs_or_paras] if isinstance(runs_or_paras, str) else runs_or_paras
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = 1.0
        runs = [(para, {})] if isinstance(para, str) else para
        for t, fmt in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(fmt.get("size", size))
            f.bold = fmt.get("bold", bold)
            f.italic = fmt.get("italic", False)
            f.color.rgb = fmt.get("color", color)


def box(x, y, w, h, content="", fill=WHITE, line=LINE, dash=False, lw=1.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
        size=12, color=DARK, bold=False, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, radius=0.12):
    b = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        b.adjustments[0] = radius
    if fill is None:
        b.fill.background()
    else:
        b.fill.solid()
        b.fill.fore_color.rgb = fill
    if line is None:
        b.line.fill.background()
    else:
        b.line.color.rgb = line
        b.line.width = Pt(lw)
        if dash:
            b.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    b.shadow.inherit = False
    if content:
        fill_frame(b.text_frame, content, size, color, bold, align, anchor)
    return b


def model(x, y, w, h, title, sub, colour=RED, fill=None):
    """A trained, frozen network: coloured border, bold coloured title."""
    return box(x, y, w, h, [[(title, dict(bold=True, color=colour, size=13))], [(sub, dict(size=10.5, color=GREY))]],
               fill=fill or WHITE, line=colour, lw=2)


def step(x, y, w, h, title, sub=None, size=12):
    paras = [[(title, dict(bold=True, size=size))]]
    if sub:
        paras.append([(sub, dict(size=10.5, color=GREY))])
    return box(x, y, w, h, paras, fill=LIGHT, line=None)


def output(x, y, w, h, content, fill=DARK, size=12):
    return box(x, y, w, h, [[(content, dict(bold=True, color=WHITE, size=size))]], fill=fill, line=None, radius=0.5)


def cube(x, y, w, h, fill=BLUE_LIGHT, line=BLUE):
    c = s.shapes.add_shape(MSO_SHAPE.CUBE, Inches(x), Inches(y), Inches(w), Inches(h))
    c.adjustments[0] = 0.3
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.color.rgb = line
    c.line.width = Pt(1.25)
    c.shadow.inherit = False
    return c


def tensor(x, y, w, h, label, note=None, fill=BLUE_LIGHT, line=BLUE, label_above=True):
    """A data/feature tensor drawn as a cube, with its shape written above (dotted leader) or below."""
    cube(x, y, w, h, fill, line)
    if label_above:
        text(x - 0.6, y - 0.42, w + 1.2, 0.35, [[(label, dict(bold=True, size=12, color=DARK))]], align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.BOTTOM)
    else:
        text(x - 0.6, y + h + 0.05, w + 1.2, 0.35, [[(label, dict(bold=True, size=12, color=DARK))]], align=PP_ALIGN.CENTER)
    if note:
        text(x - 0.6, y + h + (0.05 if label_above else 0.38), w + 1.2, 0.5, note, size=10, color=GREY, align=PP_ALIGN.CENTER)


def arrow(x1, y1, x2, y2, color=DARK, width=1.5, dash=False, head=True):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if head:
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def elbow(points, color=DARK, width=1.5):
    """A polyline of straight segments, with an arrowhead on the last one."""
    for (x1, y1), (x2, y2) in zip(points, points[1:-1]):
        arrow(x1, y1, x2, y2, color, width, head=False)
    arrow(*points[-2], *points[-1], color=color, width=width)


def tag(x, y, letter, d=0.42):
    t = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    t.fill.solid()
    t.fill.fore_color.rgb = STAGE_COLOURS[letter]
    t.line.fill.background()
    t.shadow.inherit = False
    fill_frame(t.text_frame, [[(letter, dict(bold=True, color=WHITE, size=13))]], 13, WHITE, True, PP_ALIGN.CENTER,
               MSO_ANCHOR.MIDDLE, margin=0)


def picture(path, x, y, w=None, h=None, crop=None):
    image = Image.open(path)
    if crop:
        image = image.crop(crop)
    tmp = OUT / f".tmp_{Path(path).stem}.png"
    image.save(tmp)
    iw, ih = image.size
    if w is not None and h is None:
        h = w * ih / iw
    elif h is not None and w is None:
        w = h * iw / ih
    pic = s.shapes.add_picture(str(tmp), Inches(x), Inches(y), Inches(w), Inches(h))
    pic.line.color.rgb = LINE
    pic.line.width = Pt(0.75)
    tmp.unlink()
    return w, h


def panel(x, y, w, h, letter, title, subtitle):
    box(x, y, w, h, fill=None, line=STAGE_COLOURS[letter], dash=True, lw=1.75, radius=0.03)
    tag(x + 0.18, y + 0.16, letter)
    text(x + 0.72, y + 0.14, w - 0.9, 0.5, [[(title, dict(bold=True, size=16)), ("   " + subtitle, dict(size=11.5, color=GREY))]],
         anchor=MSO_ANCHOR.MIDDLE)


OUT.mkdir(parents=True, exist_ok=True)

# ===================================== Top row: the whole pipeline =====================================
text(0.3, 0.15, 12, 0.45, [[("CourtVision architecture", dict(bold=True, size=20)),
                            ("   one phone camera  →  made / missed · form consistency · shot location", dict(size=13, color=GREY))]])
ROW = 0.8                      # top of the row
MIDY = ROW + 1.35              # vertical centre of the row

# input frame: camera JX of the first synchronised pair in the visit-2 figure
fw = 2.3
_, fh = picture(FRAME, 0.35, MIDY - 0.6, w=fw, crop=(10, 106, 596, 392))
text(0.1, MIDY - 0.6 - 0.42, fw + 0.5, 0.35, [[("Video frame  H × W × 3", dict(bold=True, size=12))]], align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.BOTTOM)
text(0.1, MIDY - 0.6 + fh + 0.05, fw + 0.5, 0.35, "phone or iPhone, 30 fps", size=10, color=GREY, align=PP_ALIGN.CENTER)
arrow(0.35 + fw, MIDY, 3.0, MIDY)

# Stage 1: detection
box(3.0, ROW + 0.35, 2.4, 2.0, fill=None, line=DARK, dash=True, lw=1.5, radius=0.06)
text(3.0, ROW + 0.42, 2.4, 0.3, [[("Stage 1  Detect", dict(bold=True, size=12.5))]], align=PP_ALIGN.CENTER)
model(3.2, ROW + 0.85, 2.0, 1.25, "YOLO11n", "fine-tuned on our court frames: ball · hoop · player", colour=RED)
arrow(5.4, MIDY, 5.85, MIDY)
tensor(5.85, MIDY - 0.4, 0.55, 0.8, "N × 6 boxes", None)
arrow(6.4, MIDY, 6.85, MIDY)

# Stage 2: tracking and shot finding
box(6.85, ROW + 0.35, 2.55, 2.0, fill=None, line=DARK, dash=True, lw=1.5, radius=0.06)
text(6.85, ROW + 0.42, 2.55, 0.3, [[("Stage 2  Track", dict(bold=True, size=12.5))]], align=PP_ALIGN.CENTER)
step(7.05, ROW + 0.85, 2.15, 0.55, "Ball + hoop tracker", size=11.5)
step(7.05, ROW + 1.5, 2.15, 0.65, "Shot finder", "upward arc → opens a shot window", size=11.5)
arrow(9.4, MIDY, 9.85, MIDY)
tensor(9.85, MIDY - 0.4, 0.55, 0.8, "T × 2 ball track", None)
SPLIT = 10.75
arrow(10.4, MIDY, SPLIT, MIDY, head=False)

# Stage 3: the three analyses (zoomed in below as panels A, B and C)
BX, BW, BH = 11.2, 3.25, 0.78
branch_y = [ROW + 0.05, ROW + 0.97, ROW + 1.89]
branches = [("A", "Made / missed", "trajectory GRU (or 1D CNN)", "P(made)"),
            ("B", "Form consistency", "pose + frozen MotionBERT", "0–100 + cue"),
            ("C", "Shot location", "4-corner homography", "court (x, y)")]
for (letter, title, sub, out), by in zip(branches, branch_y):
    elbow([(SPLIT, MIDY), (SPLIT, by + BH / 2), (BX, by + BH / 2)])
    box(BX, by, BW, BH, [[(title, dict(bold=True, size=12.5))], [(sub, dict(size=10.5, color=GREY))]],
        fill=WHITE, line=STAGE_COLOURS[letter], lw=2, align=PP_ALIGN.LEFT)
    tag(BX + BW - 0.52, by + 0.18, letter)
    elbow([(BX + BW, by + BH / 2), (BX + BW + 0.35, by + BH / 2), (BX + BW + 0.35, MIDY), (BX + BW + 0.75, MIDY)])
text(BX, ROW + 2.72, BW, 0.3, "Stage 3  Analyse each shot (details below)", size=11, color=GREY, bold=True, align=PP_ALIGN.CENTER)

# record and dashboard
RX = BX + BW + 0.75
box(RX, MIDY - 0.75, 2.05, 1.5, [[("Per-shot record", dict(bold=True, size=13))],
                                 [("time · made / missed · score · cue · court spot", dict(size=10.5, color=GREY))]],
    fill=LIGHT, line=None)
arrow(RX + 2.05, MIDY, RX + 2.45, MIDY)
box(RX + 2.45, MIDY - 0.85, 2.0, 1.7, [[("Dashboard", dict(bold=True, size=14, color=WHITE))],
                                       [("Shooting analysis · Pose consultant · Court map", dict(size=10.5, color=WHITE))],
                                       [("local GPU / cloud CPU", dict(size=10, color=MID))]], fill=DARK, line=None)

# ===================================== Panels =====================================
PY, PH = 4.35, 6.55
text(0.3, PY - 0.42, 19, 0.35, [[("Inside Stage 3", dict(bold=True, size=13)),
                                 ("   the shapes on the cubes are the data passed between steps", dict(size=11, color=GREY))]])

# ---------- A: made / missed ----------
ax, aw = 0.25, 6.55
panel(ax, PY, aw, PH, "A", "Made / missed", "trajectory GRU")
r1 = PY + 1.3
tensor(ax + 0.35, r1 - 0.05, 0.5, 0.75, "T × 2", "ball x, y")
arrow(ax + 0.9, r1 + 0.33, ax + 1.15, r1 + 0.33)
step(ax + 1.15, r1 - 0.12, 2.05, 0.9, "Rim-centred window", "0.75 s before → 1.25 s after the ball's closest approach to the rim")
arrow(ax + 3.2, r1 + 0.33, ax + 3.45, r1 + 0.33)
step(ax + 3.45, r1 - 0.12, 1.5, 0.9, "32 time steps", "positions in hoop widths, normalised")
arrow(ax + 4.95, r1 + 0.33, ax + 5.35, r1 + 0.33)
tensor(ax + 5.35, r1 - 0.05, 0.85, 0.75, "32 × 6", None)
text(ax + 4.9, r1 + 0.75, 1.65, 0.6, "x, y, vx, vy, 2 \"ball seen\" flags", size=9.5, color=GREY, align=PP_ALIGN.CENTER)

# unrolled GRU
r2 = PY + 3.0
text(ax + 0.35, r2 - 0.5, aw - 0.6, 0.3, [[("GRU (16 hidden), unrolled over 32 steps", dict(bold=True, size=11.5)),
                                           ("   skips steps where the ball is unseen", dict(size=10, color=GREY))]])
cells = [(ax + 0.45, "t = 1"), (ax + 1.55, "t = 2"), (ax + 2.95, "t = 32")]
for cx, lbl in cells:
    model(cx, r2, 0.85, 0.7, "GRU", lbl, colour=RED)
    arrow(cx + 0.425, r2 - 0.18, cx + 0.425, r2, color=GREY, width=1)
arrow(ax + 1.3, r2 + 0.35, ax + 1.55, r2 + 0.35)
arrow(ax + 2.4, r2 + 0.35, ax + 2.55, r2 + 0.35, head=False)
text(ax + 2.5, r2 + 0.12, 0.45, 0.4, "…", size=16, bold=True, align=PP_ALIGN.CENTER)
arrow(ax + 2.8, r2 + 0.35, ax + 2.95, r2 + 0.35)
arrow(ax + 3.8, r2 + 0.35, ax + 4.15, r2 + 0.35)
tensor(ax + 4.15, r2 + 0.05, 0.35, 0.6, "h₃₂: 16", None, label_above=False)
arrow(ax + 4.55, r2 + 0.35, ax + 4.8, r2 + 0.35)
step(ax + 4.8, r2 - 0.05, 1.5, 0.8, "Dropout 0.2", "Linear 16 → 2, softmax")

r3 = PY + 4.45
step(ax + 0.45, r3, 3.15, 0.75, "Average 3 seeds (17, 29, 43)", "1,186 parameters each, frozen")
arrow(ax + 3.6, r3 + 0.375, ax + 4.0, r3 + 0.375)
output(ax + 4.0, r3 + 0.05, 2.3, 0.65, "made / missed", fill=RED)
text(ax + 0.45, PY + 5.45, aw - 0.75, 1.0, [
    [("Option: ", dict(bold=True)), ("1D CNN, same input: Conv1d 6→16→16 (kernel 3), masked mean, Linear 16→2 (1,122 parameters).", {})],
    [("Unknown ", dict(bold=True)), ("if the ball was never seen. The result shows about 3 s after release, because the model needs the 1.25 s ending.", {})]],
    size=10.5, color=GREY)

# ---------- B: pose ----------
bx, bw = 7.05, 6.85
panel(bx, PY, bw, PH, "B", "Form consistency", "frozen MotionBERT, upper body")
tensor(bx + 0.35, r1 - 0.05, 0.5, 0.75, "frames", None)
arrow(bx + 0.9, r1 + 0.33, bx + 1.15, r1 + 0.33)
model(bx + 1.15, r1 - 0.12, 1.75, 0.9, "YOLO11m-pose", "1280 px, 17 joints (x, y, conf)", colour=BLUE)
arrow(bx + 2.9, r1 + 0.33, bx + 3.15, r1 + 0.33)
step(bx + 3.15, r1 - 0.12, 2.25, 0.9, "Shot window", "48 frames, −1.0 s … +0.31 s around release; mirrored to shooting hand")
arrow(bx + 5.4, r1 + 0.33, bx + 5.85, r1 + 0.33)
tensor(bx + 5.85, r1 - 0.05, 0.75, 0.75, "48 × 17 × 3", None)

elbow([(bx + 6.22, r1 + 0.75), (bx + 6.22, r2 - 0.25), (bx + 0.6, r2 - 0.25), (bx + 0.6, r2)])
step(bx + 0.25, r2, 0.85, 0.7, "Mask legs", size=11)
arrow(bx + 1.1, r2 + 0.35, bx + 1.35, r2 + 0.35)
model(bx + 1.35, r2 - 0.05, 2.5, 0.8, "MotionBERT Lite", "block 1 of 5 · pretrained, frozen", colour=BLUE,
      fill=BLUE_LIGHT)
arrow(bx + 3.85, r2 + 0.35, bx + 4.3, r2 + 0.35)
tensor(bx + 4.3, r2 + 0.0, 0.7, 0.7, "48 × 17 × 256", None, label_above=False)
arrow(bx + 5.05, r2 + 0.35, bx + 5.3, r2 + 0.35)
step(bx + 5.3, r2 - 0.05, 1.35, 0.8, "Upper body", "PCA to 240", size=11.5)

elbow([(bx + 5.97, r2 + 0.75), (bx + 5.97, r3 - 0.18), (bx + 1.6, r3 - 0.18), (bx + 1.6, r3)])
step(bx + 0.25, r3, 2.7, 0.75, "Distance to your 10 reference shots", "Mahalanobis, ÷ your typical spread")
arrow(bx + 2.95, r3 + 0.375, bx + 3.2, r3 + 0.375)
step(bx + 3.2, r3, 1.4, 0.75, "Calibrated", "logistic → 0–100", size=11.5)
arrow(bx + 4.6, r3 + 0.375, bx + 4.85, r3 + 0.375)
output(bx + 4.85, r3 + 0.05, 1.8, 0.65, "0–100 score", fill=BLUE)
step(bx + 0.25, PY + 5.4, 2.7, 0.75, "Deviation map", "4 phases × 17 joints: load · set · release · follow-through")
arrow(bx + 2.95, PY + 5.775, bx + 3.2, PY + 5.775)
box(bx + 3.2, PY + 5.4, 3.45, 0.75, [[("“Release: shooting elbow further out than your usual shots”", dict(size=11, bold=True, color=BLUE))]],
    fill=WHITE, line=BLUE, lw=1.25, radius=0.5)
text(bx + 0.25, PY + 6.2, bw - 0.45, 0.3, "Measures consistency with your own shots, not correct technique or make probability.", size=10,
     color=GREY)

# ---------- C: court ----------
cx0, cw = 14.15, 5.6
panel(cx0, PY, cw, PH, "C", "Shot location", "homography")
GREEN = STAGE_COLOURS["C"]
text(cx0 + 0.3, r1 - 0.4, 2.0, 0.3, [[("Once per camera", dict(bold=True, size=11, color=GREEN))]])
step(cx0 + 0.3, r1 - 0.08, 2.45, 0.85, "Click 4 paint corners A–D", "on one frame")
arrow(cx0 + 2.75, r1 + 0.345, cx0 + 3.05, r1 + 0.345)
box(cx0 + 3.05, r1 - 0.08, 2.25, 0.85, [[("H  (3 × 3)", dict(bold=True, size=13, color=GREEN))],
                                        [("image → painted key", dict(size=10.5, color=GREY))]], fill=WHITE, line=GREEN, lw=2)

text(cx0 + 0.3, r2 - 0.5, 2.0, 0.3, [[("Every shot", dict(bold=True, size=11, color=GREEN))]])
step(cx0 + 0.3, r2 - 0.15, 2.45, 1.0, "Shooter's foot point", "just before release; box bottom, checked against ankle keypoints")
arrow(cx0 + 2.75, r2 + 0.35, cx0 + 3.05, r2 + 0.35)
box(cx0 + 3.05, r2 - 0.15, 2.25, 1.0, [[("p_court = H · p_image", dict(bold=True, size=12))]], fill=LIGHT, line=None)
arrow(cx0 + 4.175, r1 + 0.77, cx0 + 4.175, r2 - 0.15)
step(cx0 + 0.3, r3, 5.0, 0.75, "Floor tracker", "if the camera moves and H no longer fits, the spot is withheld, never guessed")
arrow(cx0 + 2.8, r3 + 0.75, cx0 + 2.8, PY + 5.4)
hw_, hh_ = picture(HEATMAP, cx0 + 0.3, PY + 5.3, h=1.1, crop=(610, 684, 1146, 1210))
output(cx0 + 0.3 + hw_ + 0.25, PY + 5.45, 2.1, 0.6, "court (x, y)", fill=GREEN)
text(cx0 + 0.3 + hw_ + 0.25, PY + 6.08, cw - hw_ - 0.75, 0.4, "relative to the painted key", size=10, color=GREY)
arrow(cx0 + 0.3 + hw_ + 0.03, PY + 5.75, cx0 + 0.3 + hw_ + 0.25, PY + 5.75)

# ===================================== Legend =====================================
LY = 11.07
lx = 0.35
cube(lx, LY, 0.3, 0.32)
text(lx + 0.4, LY, 2.6, 0.32, "data passed on (shape)", size=10.5, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
lx += 2.6
box(lx, LY, 0.5, 0.32, fill=WHITE, line=RED, lw=2)
text(lx + 0.6, LY, 2.6, 0.32, "trained network (frozen)", size=10.5, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
lx += 2.8
box(lx, LY, 0.5, 0.32, fill=LIGHT, line=None)
text(lx + 0.6, LY, 2.4, 0.32, "fixed processing step", size=10.5, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
lx += 2.6
output(lx, LY, 0.5, 0.32, "", fill=DARK)
text(lx + 0.6, LY, 1.5, 0.32, "output", size=10.5, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
lx += 1.5
box(lx, LY, 0.5, 0.32, fill=None, line=DARK, dash=True, lw=1.5, radius=0.06)
text(lx + 0.6, LY, 1.5, 0.32, "stage", size=10.5, color=GREY, anchor=MSO_ANCHOR.MIDDLE)
text(13.5, LY, 6.2, 0.32, "Sources: courtvision/trajectory_classifier.py · courtvision/pose/live.py · app/live/court.py", size=9.5,
     color=MID, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT / "courtvision_architecture.pptx")
print("saved", OUT / "courtvision_architecture.pptx")
