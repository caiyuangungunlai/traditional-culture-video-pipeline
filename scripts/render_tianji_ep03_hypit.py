#!/usr/bin/env python3
"""倪海厦天纪第三集 — 紫微星坐命
Premium holographic 3D-model style 科普 video. 1080x1920, 30fps, 90s.
Design language from render_tianji_ep01.py. Cultural 科普 only.
"""
import math, os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1080, 1920
SW, SH = 540, 960
FPS = 30
DUR = 90.0
SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
SERIF_B = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
GOLD = (212, 175, 106)
CREAM = (245, 238, 222)

rng = np.random.default_rng(20261215)

def smooth(a, b, x):
    x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)
def ease_io(x):
    x = np.clip(x, 0, 1); return x*x*(3-2*x)
def lerp(a, b, x): return a+(b-a)*x
def win(t, a, b, fi=1.2, fo=1.2):
    return smooth(a, a+fi, t) * (1-smooth(b-fo, b, t))

# ------------------------------------------------------------------ camera
def camera(t):
    keys = [  # t, az, el, radius, target_y
        (0, -24, 12, 6.6, 0.05), (10, -6, 8, 5.4, 0.0),
        (18, 18, 13, 5.8, 0.0), (26, 6, 9, 5.2, 0.0),
        (40, -12, 11, 5.0, 0.0), (54, 10, 8, 5.0, 0.0),
        (62, -4, 10, 5.4, 0.0), (70, 14, 13, 5.9, 0.05),
        (78, 4, 9, 5.6, 0.0), (90, -6, 11, 6.5, 0.05)]
    ts = np.array([k[0] for k in keys], float)
    vals = []
    for i in range(1, 5):
        vs = np.array([k[i] for k in keys], float)
        j = int(np.clip(np.searchsorted(ts, t)-1, 0, len(ts)-2))
        x = ease_io((t-ts[j])/(ts[j+1]-ts[j]))
        vals.append(lerp(vs[j], vs[j+1], x))
    az, el, rad, ty = vals
    azr, elr = math.radians(az), math.radians(el)
    target = np.array([0.0, ty, 0.0])
    eye = target + rad*np.array([math.sin(azr)*math.cos(elr), math.sin(elr),
                                 math.cos(azr)*math.cos(elr)])
    fwd = target-eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return eye, right, up, fwd, target

FOCAL = (SH/2) / math.tan(math.radians(21))

def project(pts, eye, right, up, fwd):
    pts = np.atleast_2d(np.asarray(pts, float))
    rel = pts - eye
    z = rel @ fwd; x = rel @ right; y = rel @ up
    ok = z > 0.25
    sx = SW/2 + FOCAL*np.divide(x, z, out=np.zeros_like(x), where=ok)
    sy = SH/2 - FOCAL*np.divide(y, z, out=np.zeros_like(y), where=ok)
    return sx, sy, z, ok

SPLAT3 = [(0,0,1.0),(-1,0,.45),(1,0,.45),(0,-1,.45),(0,1,.45),
          (-1,-1,.2),(1,-1,.2),(-1,1,.2),(1,1,.2)]
SPLAT2 = [(0,0,1.0),(1,0,.5),(0,1,.5),(1,1,.25)]

def splat(img, sx, sy, col, kernel=SPLAT3):
    if len(sx) == 0: return
    xi = np.round(sx).astype(np.int32); yi = np.round(sy).astype(np.int32)
    for dx, dy, w in kernel:
        x = xi+dx; y = yi+dy
        m = (x >= 0) & (x < SW) & (y >= 0) & (y < SH)
        if not m.any(): continue
        idx = y[m]*SW + x[m]
        np.add.at(img.reshape(-1, 3), idx, col[m]*w)

def splat_pts(base, glow, pts, col, eye, right, up, fwd, base_w=0.55, glow_w=0.30):
    sx, sy, z, ok = project(pts, eye, right, up, fwd)
    if not ok.any(): return sx, sy, z, ok
    c = np.asarray(col, np.float32)
    if c.ndim == 1: c = np.tile(c, (len(pts), 1))
    splat(glow, sx[ok], sy[ok], c[ok]*glow_w, SPLAT3)
    splat(base, sx[ok], sy[ok], c[ok]*base_w, SPLAT2)
    return sx, sy, z, ok

def polyline_pts(pts, step=0.018, closed=False):
    pts = [np.asarray(p, float) for p in pts]
    if closed: pts = pts + [pts[0]]
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(2, int(np.linalg.norm(b-a)/step))
        s = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(a*(1-s) + b*s)
    out.append(pts[-1][None, :])
    return np.concatenate(out)

def circle_pts(center, radius, n=220, plane='xy', phase=0.0, tilt_x=0.0):
    a = np.linspace(0, 2*math.pi, n, endpoint=False) + phase
    if plane == 'xy':
        p = np.stack([radius*np.cos(a), radius*np.sin(a), np.zeros(n)], axis=1)
    elif plane == 'xz':
        p = np.stack([radius*np.cos(a), np.zeros(n), radius*np.sin(a)], axis=1)
    else:
        p = np.stack([np.zeros(n), radius*np.cos(a), radius*np.sin(a)], axis=1)
    if tilt_x:
        c, s = math.cos(tilt_x), math.sin(tilt_x)
        p = p @ np.array([[1,0,0],[0,c,-s],[0,s,c]]).T
    return p + np.asarray(center, float)

def rot_y(pts, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return pts @ np.array([[c,0,s],[0,1,0],[-s,0,c]]).T
def rot_x(pts, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return pts @ np.array([[1,0,0],[0,c,-s],[0,s,c]]).T
def rot_z(pts, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return pts @ np.array([[c,-s,0],[s,c,0],[0,0,1]]).T

# ------------------------------------------------------------------ background
def make_stars(n=2600):
    d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = rng.uniform(7, 16, n)[:, None]
    p = d*r
    b = rng.uniform(0.25, 1.0, n)**2
    tint = rng.uniform(0, 1, n)
    col = np.stack([0.75+0.25*tint, 0.82+0.12*tint, np.ones(n)], axis=1)
    return p.astype(np.float32), (col*b[:, None]).astype(np.float32)
STARS_P, STARS_C = make_stars()

def make_nebula(seed, blobs, base):
    r = np.random.default_rng(seed)
    img = np.zeros((SH, SW, 3), np.float32)
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    for _ in range(blobs):
        cx, cy = r.uniform(0, SW), r.uniform(0, SH)
        sx, sy = r.uniform(90, 300), r.uniform(70, 240)
        hue = r.uniform(0, 1)
        col = np.array([0.10+0.16*hue, 0.10+0.10*(1-hue), 0.30+0.22*(1-hue)])
        g = np.exp(-(((xx-cx)/sx)**2 + ((yy-cy)/sy)**2))
        img += g[:, :, None]*col[None, None, :]*r.uniform(0.10, 0.30)
    img += np.array(base, np.float32)[None, None, :]
    grad = np.linspace(1.0, 0.45, SH, dtype=np.float32)[:, None, None]
    return img*grad
NEBULA = make_nebula(23, 26, (0.006, 0.010, 0.030))*0.42

_font_cache = {}
def font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(SERIF_B if bold else SERIF, size)
    return _font_cache[key]

def draw_text(d, xy, text, size, color, bold=False, anchor='mm', alpha=255,
              spacing=0, shadow=True):
    if alpha <= 0: return
    f = font(size, bold)
    if spacing:
        widths = [d.textlength(c, font=f) for c in text]
        total = sum(widths) + spacing*(len(text)-1)
        if anchor.startswith('l'): x = xy[0]
        elif anchor.startswith('r'): x = xy[0]-total
        else: x = xy[0]-total/2
        y = xy[1]
        for c, wch in zip(text, widths):
            if shadow: d.text((x+2, y+2), c, font=f, fill=(0,0,0,alpha//2), anchor='lm')
            d.text((x, y), c, font=f, fill=color+(alpha,), anchor='lm')
            x += wch+spacing
        return
    if shadow:
        d.text((xy[0]+2, xy[1]+2), text, font=f, fill=(0,0,0,alpha//2), anchor=anchor)
    d.text(xy, text, font=f, fill=color+(alpha,), anchor=anchor)

# ------------------------------------------------------------------ taiji
def taiji_points(n_r=46, n_a=180, radius=0.78):
    pts, shade = [], []
    for i in range(n_r):
        r = radius*(i+0.5)/n_r
        na = max(12, int(n_a*r/radius))
        a = np.linspace(0, 2*math.pi, na, endpoint=False)
        x, y = r*np.cos(a), r*np.sin(a)
        d_top = np.hypot(x, y-radius/2); d_bot = np.hypot(x, y+radius/2)
        light = np.where(d_top < radius/2, 1.0,
                np.where(d_bot < radius/2, 0.0, (x > 0).astype(float)))
        eye_w = np.hypot(x, y-radius/2) < radius*0.11
        eye_b = np.hypot(x, y+radius/2) < radius*0.11
        light = np.where(eye_w, 0.0, np.where(eye_b, 1.0, light))
        pts.append(np.stack([x, y, np.zeros(na)], axis=1)); shade.append(light)
    return np.concatenate(pts), np.concatenate(shade)
TAIJI_P, TAIJI_S = taiji_points()
TAIJI_COLS = (np.array([0.30,0.45,0.95],np.float32)[None,:]*(1-TAIJI_S[:,None])
              + np.array([1.15,1.05,0.85],np.float32)[None,:]*TAIJI_S[:,None])

# ------------------------------------------------------------------ 命盘
# 命宫在寅，十二宫逆时针排布；cell (col,row) row0=top
PALACES = [
    # name, meaning, branch, cell, star name (or None)
    ('命宫', '紫微坐命 · 帝星临宫', '寅', (0,3), '紫微'),
    ('兄弟宫', '左辅来夹', '丑', (1,3), '左辅'),
    ('夫妻宫', '婚姻配偶', '子', (2,3), '太阴'),
    ('子女宫', '子女缘分', '亥', (3,3), None),
    ('财帛宫', '禄存会照', '戌', (3,2), '武曲'),
    ('疾厄宫', '身体健康', '酉', (3,1), '天梁'),
    ('迁移宫', '对宫相照', '申', (3,0), '天机'),
    ('交友宫', '朋友下属', '未', (2,0), None),
    ('官禄宫', '天魁会照', '午', (1,0), '天魁'),
    ('田宅宫', '房子家产', '巳', (0,0), '太阳'),
    ('福德宫', '福气享受', '辰', (0,1), '天同'),
    ('父母宫', '右弼来夹', '卯', (0,2), '右弼'),
]
CELL = 0.46
HALF = CELL*2

def cell_center(c, r):
    return np.array([-HALF + (c+0.5)*CELL, HALF - (r+0.5)*CELL, 0.0])

# converging dust for opening
CONV_N = 1100
CONV_A = rng.uniform(0, 2*math.pi, CONV_N)
CONV_R = rng.uniform(1.8, 3.6, CONV_N)
CONV_Z = rng.uniform(-0.9, 0.9, CONV_N)
# dust targets: random points on grid lines / cells
def dust_targets():
    pts = []
    for _ in range(CONV_N):
        if rng.random() < 0.6:  # on a grid line
            i = rng.integers(0, 5); v = -HALF + i*CELL
            u = rng.uniform(-HALF, HALF)
            pts.append([v, u, 0] if rng.random() < 0.5 else [u, v, 0])
        else:
            pts.append([rng.uniform(-HALF, HALF), rng.uniform(-HALF, HALF), 0])
    return np.array(pts)
CONV_TGT = dust_targets()

# 28 mansions ring (finale)
QUAD_COLORS = [(0.45,0.95,0.60),(1.0,0.52,0.45),(0.95,0.85,0.60),(0.42,0.62,1.0)]
QUAD_MANSIONS = ['角亢氐房心尾箕', '井鬼柳星张翼轸', '奎娄胃昴毕觜参', '斗牛女虚危室壁']
def mansion_positions():
    pos = []
    R, tilt, cy = 2.25, math.radians(24), 0.10
    for qi in range(4):
        center = qi*math.pi/2
        for j in range(7):
            a = center + (j-3)*(math.pi/2/7.6)
            x = R*math.cos(a); z = R*math.sin(a)
            y = cy + math.sin(a)*math.tan(tilt)*R*0.55
            pos.append((np.array([x, y, z]), qi, j))
    return pos
MANSIONS = mansion_positions()

SUBTITLES = [
    (2.0, 6.0, '命宫坐帝星，先别急着高兴'),
    (6.0, 10.0, '倪海厦天纪 · 第三集'),
    (11.0, 16.0, '紫微是北斗主星，人称帝星'),
    (16.0, 22.0, '坐进命宫，自带统御之象'),
    (22.0, 30.0, '先别只看命宫，要看三方四正'),
    (30.0, 36.0, '左辅来夹，身边有人帮衬'),
    (36.0, 42.0, '右弼再到，辅弼一起拱命'),
    (42.0, 48.0, '魁钺会照，贵人愿意扶一把'),
    (48.0, 54.0, '禄权科齐会，格局才算成形'),
    (54.0, 58.0, '有辅弼是众星拱月，没有就是孤君'),
    (58.0, 64.5, '命有格局，更要自己争气'),
    (64.5, 71.0, '志向先立住，路远也能走到'),
    (71.0, 78.0, '任重道远，拼的就是坚持'),
    (79.0, 84.0, '星曜是示意，关键看会照'),
    (84.0, 87.5, '下一集 · 天府星坐命'),
    (87.5, 90.0, '观天之道，执天之行'),
]
def subtitle_at(t):
    for a, b, s in SUBTITLES:
        if a <= t < b:
            return s, smooth(a, a+0.6, t)*(1-smooth(b-0.5, b, t))
    return None, 0

# chart transform state per time: focus point (chart coords), scale
def chart_state(t):
    focus = np.zeros(3); scale = 1.0
    zoom = smooth(20.0, 24.0, t) * (1 - smooth(56.0, 60.0, t))
    ming = cell_center(*PALACES[0][3])
    focus = ming * (0.24*zoom)
    scale = 1.0 + 0.10*zoom
    return focus, scale

def chart_transform(pts, t, focus, scale):
    p = (np.asarray(pts, float) - focus) * scale
    tilt = 13 + 5*math.sin(t*0.14)
    yaw = 9*math.sin(t*0.11)
    p = rot_x(p, tilt)
    p = rot_y(p, yaw)
    return p + np.array([0, 0.10, 0])

# ------------------------------------------------------------------ frame
def render_frame(t):
    eye, right, up, fwd, target = camera(t)
    az = math.degrees(math.atan2(eye[0], eye[2]))
    base = np.roll(NEBULA, int(az*0.55), axis=1).copy()
    glow = np.zeros((SH, SW, 3), np.float32)
    labels = []

    sx, sy, z, ok = project(STARS_P, eye, right, up, fwd)
    tw = 0.75 + 0.25*np.sin(t*1.7 + np.arange(len(sx))*1.37)
    splat(base, sx[ok], sy[ok], STARS_C[ok]*(tw[ok, None]*0.85), SPLAT2)

    focus, scale = chart_state(t)
    chart_vis = smooth(3.0, 6.0, t)
    palace_screen = []
    active = -1
    for a,b,i in [(22,30,0),(30,36,1),(36,42,11),(42,48,8),(48,54,4),(54,58,6)]:
        if a <= t < b: active = i

    # ---------- opening dust converges into chart (0-8) ----------
    conv = smooth(0.5, 6.5, t)
    if conv < 1 and t < 9:
        src = np.stack([CONV_R*np.cos(CONV_A + t*0.22),
                        CONV_R*np.sin(CONV_A + t*0.22)*0.85,
                        CONV_Z], axis=1)
        dst = chart_transform(CONV_TGT, t, focus, scale)
        ppos = src*(1-ease_io(conv)) + dst*ease_io(conv)
        splat_pts(base, glow, ppos,
                  np.tile(np.array([0.88,0.82,0.62], np.float32), (CONV_N,1))
                  * (0.55*(1-conv*0.5)),
                  eye, right, up, fwd)

    # ---------- chart grid ----------
    if chart_vis > 0.01:
        draw = smooth(4.5, 10.0, t)
        lines = []
        for i in range(5):
            v = -HALF + i*CELL
            lines.append([(-HALF, v, 0), (HALF, v, 0)])
            lines.append([(v, -HALF, 0), (v, HALF, 0)])
        lines.append([(-CELL, -CELL, 0), (CELL, CELL, 0)])
        lines.append([(-CELL, CELL, 0), (CELL, -CELL, 0)])
        for li, (a, b) in enumerate(lines):
            seg_draw = np.clip(draw*len(lines)-li, 0, 1)
            if seg_draw <= 0.01: continue
            end = np.array(a, float)*(1-seg_draw) + np.array(b, float)*seg_draw
            pts = polyline_pts([a, end], step=0.02)
            pts = chart_transform(pts, t, focus, scale)
            inten = 0.80 if li < 10 else 0.30
            # outer frame brighter
            if li in (0, 1, 8, 9): inten = 1.05
            splat_pts(base, glow, pts,
                      np.array([0.85,0.70,0.42], np.float32)*chart_vis*inten,
                      eye, right, up, fwd)
        # cell fills for lit palaces
        for i, (name, meaning, br, (c, r), star) in enumerate(PALACES):
            lit = smooth(20.0+i*0.8, 21.0+i*0.8, t)
            is_active = (i == active)
            # structure phase: gentle sequential shimmer 12-24
            shimmer = 0.0
            if 11 < t < 26:
                shimmer = 0.5+0.5*math.sin(t*1.4 - i*0.9)
                shimmer *= win(t, 11, 26, 2, 2)*0.35
            fill = lit*0.16 + shimmer*0.10
            if is_active:
                fill += 0.30 + 0.10*math.sin(t*3.0)
            # 三方四正 highlight
            if t >= 22 and i in (0, 4, 6, 8):
                fill += 0.22*smooth(22, 25, t)*(1-smooth(56,60,t))
            if fill > 0.01:
                ctr = cell_center(c, r)
                r2 = np.random.default_rng(300+i)
                dots = np.stack([ctr[0]+r2.uniform(-CELL/2+0.03, CELL/2-0.03, 260),
                                 ctr[1]+r2.uniform(-CELL/2+0.03, CELL/2-0.03, 260),
                                 np.zeros(260)], axis=1)
                dots = chart_transform(dots, t, focus, scale)
                col = np.array([1.0,0.82,0.45], np.float32) if (is_active or lit > 0.5) \
                      else np.array([0.55,0.65,0.95], np.float32)
                splat_pts(base, glow, dots,
                          np.tile(col, (260,1))*(fill*chart_vis),
                          eye, right, up, fwd, base_w=0.5, glow_w=0.35)
            # star dots twinkling in every cell (structure phase onward)
            tw_vis = smooth(9, 13, t)*chart_vis
            if tw_vis > 0.01:
                ctr = cell_center(c, r)
                r3 = np.random.default_rng(500+i)
                n_dots = 7
                dots = np.stack([ctr[0]+r3.uniform(-0.17, 0.17, n_dots),
                                 ctr[1]+r3.uniform(-0.17, 0.17, n_dots),
                                 np.zeros(n_dots)], axis=1)
                dots = chart_transform(dots, t, focus, scale)
                twk = 0.5+0.5*np.sin(t*2.3 + np.arange(n_dots)*1.9 + i)
                cols = np.tile(np.array([0.92,0.90,0.78], np.float32), (n_dots,1)) \
                       * (tw_vis*0.75*twk)[:,None]
                splat_pts(base, glow, dots, cols, eye, right, up, fwd,
                          base_w=0.9, glow_w=0.7)
            # screen pos for labels
            ctr = chart_transform(cell_center(c, r)[None,:], t, focus, scale)[0]
            sx2, sy2, zz, okk = project(ctr[None,:], eye, right, up, fwd)
            if okk[0]:
                appear = smooth(8.0+i*0.35, 9.5+i*0.35, t)
                palace_screen.append((sx2[0]*2, sy2[0]*2, i, appear*chart_vis))
        # center taiji + 命主
        pts = rot_z(TAIJI_P.copy(), t*16)*0.40
        pts = chart_transform(pts, t, focus, scale)
        splat_pts(base, glow, pts, TAIJI_COLS*(chart_vis*0.55),
                  eye, right, up, fwd, base_w=0.5, glow_w=0.2)
        ctr = chart_transform(np.array([[0, -0.40, 0]]), t, focus, scale)[0]
        sx2, sy2, zz, okk = project(ctr[None,:], eye, right, up, fwd)
        if okk[0] and t > 10:
            labels.append((sx2[0]*2, sy2[0]*2, '命主 · 紫微', 34, GOLD,
                           int(230*chart_vis*smooth(10,13,t)*(1-smooth(24,26,t)+smooth(62,65,t))), True, 4, 'mm'))

    # ---------- 三方四正 lines (62-80) ----------
    sf_vis = win(t, 22.0, 58.0, 1.5, 2.0)
    if sf_vis > 0.01:
        idx = [0, 4, 8, 6]  # 命 财 官 迁
        centers = [cell_center(*PALACES[i][3]) for i in idx]
        pairs = [(0,1),(1,2),(2,0),(0,3)]  # triangle + opposite
        for pi, (a, b) in enumerate(pairs):
            draw = smooth(23+pi*1.6, 25.5+pi*1.6, t)
            if draw <= 0.01: continue
            end = centers[a]*(1-draw) + centers[b]*draw
            pts = polyline_pts([centers[a], end], step=0.02)
            pts = chart_transform(pts, t, focus, scale)
            pulse = 0.7+0.3*np.sin(np.linspace(0,6,len(pts)) - t*4)
            cols = np.tile(np.array([1.0,0.84,0.48], np.float32), (len(pts),1)) \
                   * (sf_vis*0.95*pulse)[:,None]
            splat_pts(base, glow, pts, cols, eye, right, up, fwd,
                      base_w=0.8, glow_w=0.7)
        for i in idx:
            ctr = chart_transform(cell_center(*PALACES[i][3])[None,:],
                                  t, focus, scale)
            splat_pts(base, glow, ctr,
                      np.array([1.0,0.86,0.5], np.float32)[None,:]*sf_vis*1.6,
                      eye, right, up, fwd, base_w=1.1, glow_w=1.1)

    # ---------- finale: 28 mansions ring (76-90) ----------
    ring_vis = smooth(76, 81, t)
    mansion_screen = []
    if ring_vis > 0.01:
        for (pos, qi, j) in MANSIONS:
            inten = ring_vis*0.85
            sx2, sy2, zz, okk = project(pos[None,:], eye, right, up, fwd)
            mansion_screen.append((sx2[0], sy2[0], zz[0], okk[0], qi, j, inten))
            if okk[0]:
                col = np.array(QUAD_COLORS[qi], np.float32)[None,:]*(1.1*inten)
                splat(glow, sx2, sy2, col, SPLAT3)
                splat(base, sx2, sy2, col*1.3+0.25*inten, SPLAT2)
        arc_pts, arc_col = [], []
        for qi in range(4):
            for s in np.linspace(0, 1, 60):
                ang = qi*math.pi/2 + (s-0.5)*(math.pi/2)*0.94
                x = 2.25*math.cos(ang); zz2 = 2.25*math.sin(ang)
                y = 0.10 + math.sin(ang)*math.tan(math.radians(24))*2.25*0.55
                arc_pts.append(np.array([x, y, zz2])); arc_col.append(QUAD_COLORS[qi])
        ap = np.stack(arc_pts)
        acol = np.array(arc_col, np.float32)*(ring_vis*0.20)
        splat_pts(base, glow, ap, acol, eye, right, up, fwd)

    # ---------- bloom + tonemap ----------
    glow_u8 = Image.fromarray(np.clip(glow*255, 0, 255).astype(np.uint8))
    bloom = glow_u8.resize((SW//2, SH//2), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5))
    bloom = bloom.resize((SW, SH), Image.BILINEAR)
    base = base + glow*0.85 + np.asarray(bloom, np.float32)/255.0*0.85
    img = 1.0 - np.exp(-base*1.55)
    img = np.clip(img, 0, 1)**0.92
    frame = Image.fromarray((img*255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    d = ImageDraw.Draw(frame, 'RGBA')

    # ---------- overlays ----------
    ba = int(235*smooth(0.8, 2.2, t))
    if ba > 0:
        d.line([(64,86),(150,86)], fill=GOLD+(ba,), width=2)
        draw_text(d, (64,116), '倪海厦天纪 · 第三集', 34, GOLD, anchor='lm',
                  alpha=ba, spacing=3)
        draw_text(d, (64,158), '紫 微 星 坐 命', 26, (200,212,235), anchor='lm',
                  alpha=int(ba*0.8), spacing=6)
    for (x, y, txt, size, col, alpha, bold, spacing, anchor) in labels:
        draw_text(d, (x, y), txt, size, col, bold=bold, alpha=alpha,
                  spacing=spacing, anchor=anchor)
    # palace labels
    for (x, y, i, alpha_f) in palace_screen:
        name, meaning, br, (c, r), star = PALACES[i]
        lit = smooth(20.0+i*0.8, 21.0+i*0.8, t)
        is_active = (i == active)
        sf = smooth(22, 25, t)*(1-smooth(56,60,t)) if i in (0, 4, 6, 8) else 0.0
        base_alpha = 0.45 + 0.55*max(lit, sf)
        alpha = int(250*np.clip(alpha_f, 0, 1)*base_alpha)
        if alpha < 12: continue
        col = (255, 226, 160) if (is_active or sf > 0.5 or i == 0) else (232, 236, 246)
        size = 52 if is_active else 40
        draw_text(d, (x, y-14), name, size, col, bold=is_active or i == 0,
                  alpha=alpha, spacing=3)
        # branch char small at cell corner
        draw_text(d, (x-58*scale, y-64*scale), br, 26, (170,182,205),
                  alpha=int(alpha*0.75))
        if star and (lit > 0.3 or is_active):
            draw_text(d, (x+58*scale, y-62*scale), star, 30, (255,214,140),
                      alpha=int(alpha*0.95), spacing=2)
        if is_active:
            draw_text(d, (x, y+48), meaning, 34, (240,242,248),
                      alpha=alpha, spacing=3)
    # mansion labels (finale)
    for (sx2, sy2, zz, okk, qi, j, inten) in mansion_screen:
        if not okk: continue
        depth_a = float(np.clip(2.6/zz, 0.10, 1.0))
        edge = float(np.clip(min(sx2*2, W-sx2*2)/90.0, 0, 1))
        alpha = int(105*np.clip(inten, 0, 1)*depth_a*edge)
        if alpha < 14: continue
        col = tuple(int(v*255) for v in QUAD_COLORS[qi])
        draw_text(d, (sx2*2, sy2*2-30), QUAD_MANSIONS[qi][j], 28, col, alpha=alpha)
    # opening title
    ta = smooth(1.8, 3.4, t)*(1-smooth(8.4, 9.8, t))
    if ta > 0.02:
        alpha = int(255*ta)
        draw_text(d, (W/2, 380), '倪海厦天纪', 104, CREAM, bold=True,
                  alpha=alpha, spacing=22)
        d.line([(W/2-180,466),(W/2+180,466)], fill=GOLD+(int(alpha*0.85),), width=2)
        draw_text(d, (W/2, 528), '第三集 · 紫微星坐命', 48, GOLD, alpha=alpha,
                  spacing=12)
    # section cards
    cards = [(11.5, 15.5, '北斗帝星'), (58.5, 58.6, '三方四正')]
    for a, b, txt in cards:
        vis = smooth(a, a+1.2, t)*(1-smooth(b-0.8, b, t))
        if vis > 0.02:
            draw_text(d, (W/2, 300), txt, 72, CREAM, bold=True,
                      alpha=int(255*vis), spacing=18)
            d.line([(W/2-110,356),(W/2+110,356)],
                   fill=GOLD+(int(200*vis),), width=2)
    # active palace big card during tour
    if active >= 0:
        vis = 0.9
        if vis > 0.02:
            name, meaning = PALACES[active][0], PALACES[active][1]
            draw_text(d, (W/2, 248), name, 84, CREAM, bold=True,
                      alpha=int(255*vis), spacing=16)
            draw_text(d, (W/2, 324), meaning, 42, GOLD,
                      alpha=int(255*vis), spacing=8)

    # ---------- 励志语录 (58-78) ----------
    QUOTES = [(58.0,64.5,'天行健，君子以自强不息','——《周易·乾卦》'),
              (64.5,71.0,'志不立，天下无可成之事','——王阳明'),
              (71.0,78.0,'士不可以不弘毅，任重而道远','——《论语·泰伯》')]
    for a,b,q,src in QUOTES:
        vis = smooth(a,a+1.0,t)*(1-smooth(b-0.8,b,t))
        if vis>0.02:
            d.rectangle([0,760,W,1160], fill=(4,6,18,int(150*vis)))
            draw_text(d,(W/2,930),q,58,(255,226,160),bold=True,alpha=int(255*vis),spacing=4)
            d.line([(W/2-140,1006),(W/2+140,1006)],fill=GOLD+(int(210*vis),),width=2)
            draw_text(d,(W/2,1060),src,36,(220,228,242),alpha=int(255*vis),spacing=4)
    # closing title
    fa = smooth(85.5, 87.5, t)
    if fa > 0.02:
        draw_text(d, (W/2, 340), '观天之道 · 执天之行', 66, CREAM, bold=True,
                  alpha=int(255*fa), spacing=14)
    # subtitle
    s, alpha_f = subtitle_at(t)
    if s and alpha_f > 0.02:
        alpha = int(255*alpha_f)
        draw_text(d, (W/2, H-215), s, 47, (240,242,248), alpha=alpha, spacing=5)
        d.line([(W/2-46,H-262),(W/2+46,H-262)], fill=GOLD+(int(alpha*0.8),), width=2)
    fo = smooth(6, 9, t)
    if fo > 0.02:
        draw_text(d, (W/2, H-72), '传统文化科普 · 不构成决策建议', 25,
                  (160,172,196), alpha=int(200*fo), spacing=3)
    return frame

# ------------------------------------------------------------------ audio
def make_audio(path):
    sr = 44100; n = int(DUR*sr)
    t = np.arange(n)/sr
    audio = np.zeros((n, 2), np.float32)
    sections = [(0,10,130.81),(10,26,146.83),(26,62,164.81),
                (62,78,196.0),(78,90,130.81)]
    for a, b, root in sections:
        i0, i1 = int(a*sr), int(b*sr)
        tt = t[i0:i1]-a
        env = np.minimum(1, tt/2.5)*np.minimum(1, (b-a-tt)/2.5)
        for mult, amp in [(1,0.16),(1.5,0.07),(2,0.09),(2.5,0.035),(3,0.03)]:
            f = root*mult
            ph = 2*math.pi*f*tt
            audio[i0:i1,0] += amp*env*np.sin(ph)
            audio[i0:i1,1] += amp*env*np.sin(ph*1.0015+0.4)
    for start in np.arange(0.5, 8, 1.6):
        i0 = int(start*sr); L = int(0.5*sr)
        tt = np.arange(L)/sr
        env = np.exp(-tt*7)
        audio[i0:i0+L] += (0.20*env*np.sin(2*math.pi*55*tt))[:, None]
    scale = [261.63,293.66,329.63,392.0,440.0,523.25,587.33,659.25,784.0,880.0]
    events = [(2.0,4),(11.0,2),(16.0,4),(21.0,5)]
    for i in range(12):  # palace ignitions
        events.append((22.2+i*2.8, i % 10))
    events += [(63.0,9),(67.5,7),(72.5,5),(79.0,9),(84.0,7),(87.5,5)]
    for start, idx in events:
        f = scale[idx]
        i0 = int(start*sr); L = int(2.2*sr)
        if i0+L > n: L = n-i0
        tt = np.arange(L)/sr
        env = np.exp(-tt*2.6)*(1-np.exp(-tt*90))
        tone = np.sin(2*math.pi*f*tt) + 0.35*np.sin(2*math.pi*f*2*tt)*np.exp(-tt*5) \
               + 0.12*np.sin(2*math.pi*f*3*tt)*np.exp(-tt*9)
        pan = 0.5+0.3*math.sin(start*1.3)
        audio[i0:i0+L,0] += 0.16*env*tone*(1-pan*0.5)
        audio[i0:i0+L,1] += 0.16*env*tone*(0.5+pan*0.5)
    fade = np.minimum(1, t/1.2)*np.minimum(1, (DUR-t)/2.5)
    audio *= fade[:, None]
    audio = np.tanh(audio*1.15)*0.82
    pcm = (audio*32767).astype(np.int16)
    import wave
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

# ------------------------------------------------------------------ main
def render_segment(t0, t1, out):
    frames = int(round((t1-t0)*FPS))
    cmd = ['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
           '-r',str(FPS),'-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p',
           '-crf','18','-preset','medium', out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for i in range(frames):
        frame = render_frame(t0 + i/FPS)
        proc.stdin.write(np.asarray(frame, np.uint8).tobytes())
    proc.stdin.close(); proc.wait()
    print('segment done', out, flush=True)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    here = os.path.dirname(os.path.abspath(__file__))
    if mode == 'test':
        times = [float(x) for x in sys.argv[2:]] or [5,14,22,27.5,36,48,60,68,74,83,88]
        for tt in times:
            img = render_frame(tt)
            p = os.path.join(here, f'tianji-ep03test-{tt:05.1f}.png')
            img.save(p); print(p)
    elif mode == 'segment':
        render_segment(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    elif mode == 'full':
        seg_dir = os.path.join(here, 'segments_tianji_ep03_hypit')
        os.makedirs(seg_dir, exist_ok=True)
        bounds = [(0,22.5),(22.5,45),(45,67.5),(67.5,90)]
        procs = []
        for i, (a, b) in enumerate(bounds):
            out = os.path.join(seg_dir, f'seg{i}.mp4')
            procs.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), 'segment',
                 str(a), str(b), out]))
        audio_path = os.path.join(here, 'audio_tianji_ep03_hypit.wav')
        make_audio(audio_path)
        for p in procs: p.wait()
        lst = os.path.join(seg_dir, 'list.txt')
        with open(lst, 'w') as f:
            for i in range(4): f.write(f"file 'seg{i}.mp4'\n")
        final = os.path.expanduser('~/workspace/your_files/tianji-ep03-hypit.mp4')
        os.makedirs(os.path.dirname(final), exist_ok=True)
        subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',lst,
                        '-i',audio_path,'-c:v','copy','-c:a','aac','-b:a','160k',
                        '-shortest', final], check=True)
        print('FINAL', final)
