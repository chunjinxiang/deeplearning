"""Guided desktop calibration UI. Pixel transforms only; no CV fitting/tracking.

A/B/C/D trace a perimeter, mapped explicitly to the existing named contract.
The first A defines a physical corner for this session, never screen-left.
"""
import textwrap

import cv2
import numpy as np

from courtvision.court_registration_v2.video_tracking import NAMES

GUIDE_NAMES = (NAMES[0], NAMES[2], NAMES[3], NAMES[1])
LABELS = ('A: Basket start', 'B: Free throw, same side',
          'C: Free throw, other side', 'D: Basket, other side')
STEPS = (
    'Choose either corner where a long side of the paint meets the basket baseline.',
    'Follow that SAME long paint boundary away from the basket. Click where it meets the free-throw line.',
    'Follow the free-throw line ACROSS the paint to the opposite corner.',
    'Follow the OTHER long paint boundary back toward the basket baseline.',
)
COLORS = ((70, 210, 255), (245, 210, 80), (110, 230, 120), (225, 130, 235))
EDGES = ((0, 1, 'First side A-B'), (1, 2, 'Free-throw line B-C'),
         (2, 3, 'Other side C-D'), (3, 0, 'Basket baseline D-A'))
PANEL_WIDTH = 360
MIN_HEIGHT = 690


def text(canvas, value, xy, scale=.48, color=(235, 239, 244), thickness=1):
    cv2.putText(canvas, value, tuple(map(int, xy)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def tag(canvas, value, xy, color, scale=.43, occupied=None):
    (w, h), baseline = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    candidates = [(0,0)] if occupied is None else [(0,0),(0,35),(-w-20,0),(-w-20,35),(0,-35),(0,70),(-w-20,-35)]
    best = None
    for dx,dy in candidates:
        x = int(np.clip(xy[0]+dx, 3, max(3, canvas.shape[1] - w - 8)))
        y = int(np.clip(xy[1]+dy, h + 6, canvas.shape[0] - baseline - 5))
        box = (x-3,y-h-4,x+w+4,y+baseline+3)
        overlap = sum(max(0,min(box[2],b[2])-max(box[0],b[0])) *
                      max(0,min(box[3],b[3])-max(box[1],b[1])) for b in occupied or [])
        if best is None or overlap < best[0]: best = (overlap,x,y,box)
        if not overlap: break
    _,x,y,box=best
    if occupied is not None: occupied.append(box)
    cv2.rectangle(canvas, (x-3, y-h-4), (x+w+4, y+baseline+3), (24, 28, 34), -1)
    text(canvas, value, (x, y), scale, color)


def paint_diagram(active=None, placed=()):
    canvas = np.full((280, PANEL_WIDTH, 3), (25, 32, 40), np.uint8)
    q = np.array([[76, 205], [76, 65], [284, 65], [284, 205]])
    text(canvas, 'FREE-THROW LINE', (100, 26), .52, COLORS[1], 2)
    cv2.rectangle(canvas, tuple(q[1]), tuple(q[3]), (58, 68, 74), -1)
    cv2.ellipse(canvas, (180, 65), (55, 44), 0, 180, 360, COLORS[1], 1, cv2.LINE_AA)
    for i, j, _ in EDGES:
        cv2.line(canvas, tuple(q[i]), tuple(q[j]), COLORS[i], 3, cv2.LINE_AA)
        a = (.65*q[i]+.35*q[j]).astype(int); b = (.35*q[i]+.65*q[j]).astype(int)
        cv2.arrowedLine(canvas, tuple(a), tuple(b), COLORS[i], 2, tipLength=.22)
    text(canvas, 'PAINT', (151, 140), .65)
    text(canvas, 'A-B', (17, 145), .45, COLORS[0])
    text(canvas, 'C-D', (302, 145), .45, COLORS[2])
    for i, pos in enumerate(q):
        if i == active: cv2.circle(canvas, tuple(pos), 22, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pos), 16, (25, 32, 40), -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(pos), 16, COLORS[i], -1 if i in placed else 2, cv2.LINE_AA)
        text(canvas, 'ABCD'[i], pos+[-8, 8], .75, (15, 20, 25) if i in placed else COLORS[i], 2)
    text(canvas, 'BASKET BASELINE', (104, 238), .52, COLORS[3], 2)
    cv2.circle(canvas, (180, 258), 9, (220, 225, 230), 2)
    cv2.line(canvas, (160, 273), (200, 273), (220, 225, 230), 2)
    return canvas


class PickerState:
    """Editable points in guided order plus a native-pixel zoom/pan viewport."""
    def __init__(self, width, height, display_width, display_height, points=None):
        self.width, self.height = width, height
        self.dw, self.dh = display_width, display_height
        self.xy = [[float(points[n][k]) for k in ('x', 'y')] for n in GUIDE_NAMES] if points else []
        self.active = len(self.xy) if len(self.xy) < 4 else None
        self.history = []
        self.fit()

    def fit(self):
        self.zoom = 1.
        self.origin = np.array([0., 0.])

    @property
    def span(self): return np.array([self.width, self.height]) / self.zoom

    def to_native(self, x, y):
        return self.origin + (np.array([x, y]) + .5) * self.span / [self.dw, self.dh] - .5

    def to_display(self, xy):
        return (np.asarray(xy) + .5 - self.origin) * [self.dw, self.dh] / self.span - .5

    def zoom_at(self, x, y, factor):
        if not (0 <= x < self.dw and 0 <= y < self.dh): return
        anchor = self.to_native(x, y) + .5
        self.zoom = float(np.clip(self.zoom * factor, 1, 16))
        self.origin = np.clip(anchor - (np.array([x, y])+.5)*self.span/[self.dw, self.dh],
                              0, np.array([self.width, self.height])-self.span)

    def pan(self, dx, dy):
        self.origin = np.clip(self.origin - np.array([dx, dy])*self.span/[self.dw, self.dh],
                              0, np.array([self.width, self.height])-self.span)

    def select(self, index):
        if 0 <= index < min(4, len(self.xy)+1):
            self.active = index
            return True
        return False

    def _remember(self):
        self.history.append(([p[:] for p in self.xy], self.active))

    def click(self, x, y):
        if self.active is None or not (0 <= x < self.dw and 0 <= y < self.dh): return False
        point = self.to_native(x, y)
        if not (0 <= point[0] < self.width and 0 <= point[1] < self.height): return False
        self._remember()
        if self.active < len(self.xy): self.xy[self.active] = point.tolist()
        else: self.xy.append(point.tolist())
        self.active = len(self.xy) if len(self.xy) < 4 else None
        return True

    def undo(self):
        if self.history: self.xy, self.active = self.history.pop()

    def reset(self):
        self._remember()
        self.xy, self.active = [], 0

    def named(self):
        if len(self.xy) != 4:
            raise ValueError('Place all four visible corners A, B, C and D. Choose a clearer frame if one is hidden.')
        points = {n: dict(x=p[0], y=p[1], visibility='visible') for n, p in zip(GUIDE_NAMES, self.xy)}
        return {n: points[n] for n in NAMES}

    def image(self, native):
        sx, sy = np.array([self.dw, self.dh]) / self.span
        transform = np.array([[sx, 0, (.5-self.origin[0])*sx-.5],
                              [0, sy, (.5-self.origin[1])*sy-.5]])
        return cv2.warpAffine(native, transform, (self.dw, self.dh), flags=cv2.INTER_LINEAR)

    def annotated(self, native, *, edges=True):
        shown = self.image(native)
        points = [self.to_display(p) for p in self.xy]
        for i, j, label in EDGES:
            if i >= len(points) or j >= len(points): continue
            a, b = np.rint(points[i]).astype(int), np.rint(points[j]).astype(int)
            cv2.line(shown, tuple(a), tuple(b), COLORS[i], 2, cv2.LINE_AA)
        occupied=[]
        for i, p in enumerate(points):
            if not (0 <= p[0] < self.dw and 0 <= p[1] < self.dh): continue
            q = tuple(np.rint(p).astype(int))
            cv2.circle(shown, q, 7, COLORS[i], 2, cv2.LINE_AA)
            cv2.drawMarker(shown, q, COLORS[i], cv2.MARKER_CROSS, 13, 1)
            tag(shown, LABELS[i], p+[10, -12], COLORS[i], occupied=occupied)
        if edges and self.zoom == 1:
            for i,j,label in EDGES:
                if max(i,j) < len(points):
                    tag(shown,label,(points[i]+points[j])*.5+[0,18],COLORS[i],.4,occupied)
        return shown


def display_size(native):
    h, w = native.shape[:2]
    dw = max(32, min(900, w, round(w*520/h)))
    return dw, max(1, round(h*dw/w))


def calibration_preview(native, points, title='Check your four corners'):
    h, w = native.shape[:2]; dw, dh = display_size(native)
    state = PickerState(w, h, dw, dh, points)
    canvas = np.full((max(MIN_HEIGHT, dh+140), dw+PANEL_WIDTH, 3), (18, 23, 29), np.uint8)
    canvas[:dh, :dw] = state.annotated(native)
    text(canvas, title, (dw+14, 30), .59, thickness=2)
    canvas[60:340, dw:] = paint_diagram(placed=range(4))
    for i, label in enumerate(LABELS): text(canvas, label, (dw+14, 377+i*30), .49, COLORS[i])
    lines = ['A-D must follow the basket baseline.', 'B-C must follow the free-throw line.',
             'A-B and C-D are the long paint sides.', 'A good shape does not prove correct lines.',
             'Wrong corner? Open the picker and choose', 'A, B, C or D to replace just that point.',
             'Confirm only after checking all labels.']
    for i, line in enumerate(lines): text(canvas, line, (dw+14, 510+i*24), .44)
    text(canvas, 'Your selected video frame - lines may look slanted because of perspective.', (12, dh+30), .47)
    text(canvas, 'The diagram is a local guide, not the screen direction or a measured full court.', (12, dh+57), .45)
    return canvas


def pick_corners(native_bgr, initial=None, *, identity_guide=None):
    """Native OpenCV window. Wheel zooms at cursor; middle drag pans; A-D edit."""
    height, width = native_bgr.shape[:2]; dw, dh = display_size(native_bgr)
    state = PickerState(width, height, dw, dh, initial)
    title = 'CourtVision - guided paint corners'
    action = None; drag = None; show_guide = False
    buttons = [('Undo [U]', 'undo'), ('Reset [R]', 'reset'), ('Zoom -', '-'), ('Zoom +', '+'),
               ('Fit [F]', 'fit'), ('Saved guide [G]', 'guide'), ('Use draft [Enter]', 'accept'), ('Cancel [Esc]', 'cancel')]

    def control(command):
        nonlocal action, show_guide
        if command == 'undo': state.undo()
        elif command == 'reset': state.reset(); show_guide = False
        elif command == 'fit': state.fit()
        elif command in {'+', '-'} and not show_guide: state.zoom_at(dw/2, dh/2, 1.5 if command == '+' else 1/1.5)
        elif command == 'guide' and identity_guide is not None: show_guide = not show_guide
        elif command == 'cancel': action = 'cancel'
        elif command == 'accept' and len(state.xy) == 4 and state.active is None: action = 'accept'

    def on_mouse(event, x, y, flags, param):
        nonlocal drag
        if event == cv2.EVENT_LBUTTONDOWN:
            if x < dw and not show_guide: state.click(x, y)
            elif dw <= x < dw+PANEL_WIDTH:
                if 394 <= y < 494:
                    state.select((y-394)//25); show_current()
                for i, (_, command) in enumerate(buttons):
                    bx, by = dw+12+(i%2)*174, 508+(i//2)*43
                    if bx <= x < bx+162 and by <= y < by+34: control(command)
        if event == cv2.EVENT_MOUSEWHEEL and not show_guide:
            delta = (flags >> 16) & 0xffff
            if delta >= 32768: delta -= 65536
            if delta: state.zoom_at(x, y, 1.5 if delta > 0 else 1/1.5)
        if event == cv2.EVENT_MBUTTONDOWN and x < dw and y < dh and not show_guide: drag = (x, y)
        if event == cv2.EVENT_MBUTTONUP: drag = None
        if event == cv2.EVENT_MOUSEMOVE and drag is not None:
            state.pan(x-drag[0], y-drag[1]); drag = (x, y)

    def show_current():
        nonlocal show_guide
        show_guide = False

    def view():
        canvas = np.full((max(MIN_HEIGHT, dh+140), dw+PANEL_WIDTH, 3), (18, 23, 29), np.uint8)
        canvas[:dh, :dw] = state.annotated(native_bgr)
        if show_guide:
            gh, gw = identity_guide.shape[:2]; scale = min(dw/gw, dh/gh)
            guide = cv2.resize(identity_guide, (round(gw*scale), round(gh*scale)))
            canvas[:dh, :dw] = 20
            canvas[:guide.shape[0], :guide.shape[1]] = guide
            tag(canvas[:dh, :dw], 'SAVED IDENTITIES - read only; G returns to your frame', (12, 24), (255,255,255))
        active = state.active
        heading = 'Four corners placed' if active is None else (
            'Correct corner '+ 'ABCD'[active] if active < len(state.xy) else f'Step {active+1} of 4')
        text(canvas, heading, (dw+14, 29), .65, thickness=2)
        instruction = 'Check A-D. To correct one point, click its row below. Enter accepts a draft, not confirmation.' if active is None else STEPS[active]
        for i, line in enumerate(textwrap.wrap(instruction, 40)):
            text(canvas, line, (dw+14, 60+i*21), .45)
        canvas[112:392, dw:] = paint_diagram(active, range(len(state.xy)))
        for i, label in enumerate(LABELS):
            if i == active: cv2.rectangle(canvas, (dw+8, 394+i*25), (dw+350, 418+i*25), (55,62,70), -1)
            text(canvas, label + ('  [set]' if i < len(state.xy) else ''), (dw+14, 411+i*25), .46, COLORS[i])
        for i, (label, command) in enumerate(buttons):
            bx, by = dw+12+(i%2)*174, 508+(i//2)*43
            enabled = not (command == 'guide' and identity_guide is None) and not (command == 'accept' and (len(state.xy)!=4 or state.active is not None))
            cv2.rectangle(canvas, (bx, by), (bx+162, by+34), (65,78,85) if enabled else (33,37,42), -1)
            text(canvas, label, (bx+8, by+22), .44, (235,239,244) if enabled else (125,130,135))
        for i, line in enumerate([
            f'Zoom {state.zoom:.2f}x | Wheel at cursor or +/- | Middle-drag / arrows: pan | F: fit',
            'Click A/B/C/D in the list (or press A-D / 1-4) to correct just that point.',
            'Perspective can make court lines look slanted. Follow the actual paint boundaries.',
            'A can start on EITHER basket corner. Never assume permanent screen left/right.',
            'Keep A/B/C/D on the SAME physical corners when reinitializing. G: saved guide.',
        ]): text(canvas, line, (10, dh+27+i*24), .43)
        return canvas

    try:
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(title, on_mouse)
        while action is None:
            cv2.imshow(title, view())
            key = cv2.waitKeyEx(30)
            if key in (27,): control('cancel')
            elif key in (10, 13): control('accept')
            elif key in (8, ord('u'), ord('U')): control('undo')
            elif key in (ord('r'), ord('R')): control('reset')
            elif key in (ord('f'), ord('F')): control('fit')
            elif key in (ord('g'), ord('G')): control('guide')
            elif key in (ord('+'), ord('=')): control('+')
            elif key == ord('-'): control('-')
            elif key in (2424832, 2555904, 2490368, 2621440):
                state.pan(*{2424832:(60,0),2555904:(-60,0),2490368:(0,60),2621440:(0,-60)}[key])
            elif key in list(map(ord, 'abcdABCD1234')):
                i = 'abcd'.find(chr(key).lower()) if not chr(key).isdigit() else int(chr(key))-1
                state.select(i); show_current()
            if action is None and cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: action = 'cancel'
        return state.named() if action == 'accept' else None
    except cv2.error as exc:
        raise RuntimeError('The corner picker needs a local desktop kernel with OpenCV windows. No calibration was confirmed.') from exc
    finally:
        try: cv2.destroyWindow(title)
        except cv2.error: pass
