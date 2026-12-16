#!/usr/bin/env python3
"""周易六十四卦 · 第三集 屯卦 — premium cosmos / hexagram 科普 video.
1080x1920, 30fps, 90s. Reuses the visual system from render_tianji_ep01.py.
Teacher viewpoints are paraphrased with attribution; no long quotations.
"""
import os, sys, subprocess, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Reuse nebula, stars, taiji point cloud, projection, fonts and text drawing.
from render_tianji_ep01 import (
    W, H, SW, SH, FPS, GOLD, CREAM, PALE, NEBULA, STARS_P, STARS_C,
    TAIJI_P, TAIJI_S, smooth, ease_io, lerp, win, project, splat, splat_pts,
    polyline_pts, circle_pts, rot_x, rot_y, rot_z, draw_text, SPLAT2, SPLAT3,
)

DUR = 90.0
LINE_Y = np.array([-0.625 + i * 0.25 for i in range(6)], float)  # bottom -> top
STAGES = [
    ("初九", "磐桓", "徘徊难进，先站稳脚跟"),
    ("六二", "屯如邅如", "进退两难，不急于求成"),
    ("六三", "即鹿无虞", "追鹿无向导，见机而止"),
    ("六四", "乘马班如", "骑马徘徊，求援同行"),
    ("九五", "屯其膏", "恩泽未施，小事可成"),
    ("上六", "泣血涟如", "困极思变，守正待时"),
]
SUBTITLES = [
    (2.0, 6.2, "水雷屯，万事开头难"),
    (6.2, 10.0, "上坎为水，下震为雷"),
    (10.5, 14.0, "云雷交加，草木初生"),
    (14.0, 17.4, "难在开头，贵在坚持"),
    (17.6, 21.0, "卦辞：元亨利贞"),
    (21.0, 24.2, "勿用有攸往，利建侯"),
    (24.2, 26.0, "不急远行，先立根基"),
    (26.4, 32.4, "初九磐桓：徘徊难进，先站稳脚跟"),
    (33.0, 39.0, "六二屯如邅如：进退两难，不急求成"),
    (39.7, 45.7, "六三即鹿无虞：无向导，见机而止"),
    (46.3, 52.3, "六四乘马班如：徘徊求援，结伴同行"),
    (53.0, 59.0, "九五屯其膏：恩泽未施，小事可成"),
    (59.7, 65.7, "上六泣血涟如：困极思变，守正待时"),
    (66.5, 71.0, "一卦看时机"),
    (71.0, 76.0, "一卦看德行"),
    (76.5, 79.5, "合抱之木，生于毫末"),
    (79.5, 82.5, "千里之行，始于足下"),
    (82.5, 85.5, "天行健，君子以自强不息"),
    (85.8, 88.2, "下一集 · 蒙卦 · 启蒙养正"),
    (88.2, 90.0, "万事开头难，难后是通途"),
]

def subtitle_at(t):
    for a, b, s in SUBTITLES:
        if a <= t < b:
            return s, smooth(a, a + 0.55, t) * (1 - smooth(b - 0.45, b, t))
    return None, 0.0

# ---------------------------------------------------------------- camera / group
def camera(t):
    keys = [
        (0, -14, 7, 6.0, 0.0), (10, -5, 6, 5.55, 0.0),
        (17, 7, 8, 5.75, 0.02), (26, -8, 7, 5.55, 0.0),
        (40, 10, 9, 5.65, 0.02), (54, -11, 8, 5.45, 0.04),
        (66, 6, 7, 5.75, 0.05), (80, -4, 8, 6.05, 0.02),
        (90, 3, 7, 6.35, 0.0),
    ]
    ts = np.array([k[0] for k in keys], float)
    vals = []
    for i in range(1, 5):
        vs = np.array([k[i] for k in keys], float)
        j = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2))
        x = ease_io((t - ts[j]) / (ts[j + 1] - ts[j]))
        vals.append(lerp(vs[j], vs[j + 1], x))
    az, el, rad, ty = vals
    azr, elr = math.radians(az), math.radians(el)
    target = np.array([0.0, ty, 0.0])
    eye = target + rad * np.array([
        math.sin(azr) * math.cos(elr), math.sin(elr),
        math.cos(azr) * math.cos(elr)])
    fwd = target - eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return eye, right, up, fwd

def group_params(t):
    # cx, cy, scale keyframes
    keys = [
        (0, 0.0, -0.04, 0.94), (10, 0.0, -0.02, 0.92),
        (12, -0.30, 0.10, 0.82), (16.8, -0.30, 0.10, 0.82),
        (18.2, 0.0, 0.31, 0.78), (25.5, 0.0, 0.31, 0.78),
        (27.0, 0.0, 0.13, 0.90), (65.5, 0.0, 0.13, 0.90),
        (67.0, 0.0, 0.34, 0.70), (79.5, 0.0, 0.34, 0.70),
        (81.0, 0.0, 0.06, 0.74), (90, 0.0, 0.02, 0.68),
    ]
    ts = np.array([k[0] for k in keys], float)
    out = []
    for i in range(1, 4):
        vs = np.array([k[i] for k in keys], float)
        j = int(np.clip(np.searchsorted(ts, t) - 1, 0, len(ts) - 2))
        x = ease_io((t - ts[j]) / (ts[j + 1] - ts[j]))
        out.append(lerp(vs[j], vs[j + 1], x))
    cx, cy, scale = out
    if t < 10:
        ry = 13 * math.sin(t * 0.42)
    elif t < 26:
        ry = 17 * math.sin((t - 10) * 0.30)
    elif t < 66:
        ry = 20 * math.sin((t - 26) * 0.24)
    elif t < 80:
        ry = 11 * math.sin((t - 66) * 0.30)
    else:
        ry = 8 * math.sin((t - 80) * 0.25)
    rx = -4 + 2.5 * math.sin(t * 0.21)
    return cx, cy, scale, ry, rx

def transform_group(pts, t):
    cx, cy, scale, ry, rx = group_params(t)
    p = np.asarray(pts, float) * scale
    p = rot_y(p, ry)
    p = rot_x(p, rx)
    return p + np.array([cx, cy, 0.0])

def project_full(pts, eye, right, up, fwd):
    sx, sy, z, ok = project(pts, eye, right, up, fwd)
    return sx * 2, sy * 2, z, ok

def mix_color(a, b, x):
    return tuple(int(round(lerp(a[i], b[i], float(np.clip(x, 0, 1))))) for i in range(3))

# ---------------------------------------------------------------- hexagram bars
def bar_intensity(i, t):
    if t < 10:
        return smooth(1.0 + i * 1.05, 2.1 + i * 1.05, t)
    if 26 <= t < 66:
        stage = min(5, int((t - 26) / (40 / 6)))
        local = ((t - 26) % (40 / 6)) / (40 / 6)
        if i < stage:
            return 0.58
        if i == stage:
            pulse = 0.88 + 0.12 * math.sin(t * 4.2)
            return min(1.25, (0.72 + 0.45 * smooth(0, 0.28, local)) * pulse)
        return 0.34
    if t >= 80:
        return 0.92
    return 0.86

def draw_hexagram(frame, t, eye, right, up, fwd):
    """Draw six metallic yin bars (split in the middle) as true 3D boxes."""
    layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer, 'RGBA')
    centers = []
    face_defs = [
        ((0, 1, 2, 3), 0.34), ((0, 1, 5, 4), 0.45),
        ((0, 3, 7, 4), 0.62), ((1, 2, 6, 5), 0.58),
        ((3, 2, 6, 7), 1.18), ((4, 5, 6, 7), 1.0),
    ]
    stage = min(5, int((t - 26) / (40 / 6))) if 26 <= t < 66 else -1
    for i, y0 in enumerate(LINE_Y):
        inten = bar_intensity(i, t)
        if inten <= 0.01:
            centers.append(None)
            continue
        reveal = smooth(1.0 + i * 1.05, 2.1 + i * 1.05, t) if t < 10 else 1.0
        hy, hz = 0.052, 0.092
        yang = i in (0, 4)  # 屯卦: 初九、九五为阳爻
        seg_half = (0.72 if yang else 0.29) * max(0.06, reveal)
        for seg_cx in ((0.0,) if yang else (-0.43, 0.43)):
            x_lo, x_hi = seg_cx - seg_half, seg_cx + seg_half
            corners = np.array([
                [x_lo, y0-hy, -hz], [x_hi, y0-hy, -hz], [x_hi, y0+hy, -hz], [x_lo, y0+hy, -hz],
                [x_lo, y0-hy,  hz], [x_hi, y0-hy,  hz], [x_hi, y0+hy,  hz], [x_lo, y0+hy,  hz],
            ], float)
            world = transform_group(corners, t)
            sx, sy, z, ok = project_full(world, eye, right, up, fwd)
            center_world = transform_group(np.array([[0, y0, 0.10]]), t)
            csx, csy, cz, cok = project_full(center_world, eye, right, up, fwd)
            centers.append((float(csx[0]), float(csy[0])) if cok[0] else None)
            if not ok.all():
                continue
            warning = (stage == 5 and i == 5)
            base_col = (255, 126, 62) if warning else (255, 205, 105)
            dim_col = (92, 58, 34) if warning else (105, 76, 34)
            col = mix_color(dim_col, base_col, min(1.0, inten))
            alpha = int(255 * np.clip(0.35 + inten * 0.75, 0, 1))
            faces = []
            for idxs, shade in face_defs:
                faces.append((float(np.mean(z[list(idxs)])), idxs, shade))
            for _, idxs, shade in sorted(faces, key=lambda x: -x[0]):
                pts = [(float(sx[j]), float(sy[j])) for j in idxs]
                fc = tuple(int(min(255, c * shade)) for c in col)
                d.polygon(pts, fill=fc + (alpha,))
                d.line(pts + [pts[0]], fill=(255, 238, 190, int(alpha * 0.55)), width=2)
            # metallic gradient bands on front face
            front = [(float(sx[j]), float(sy[j])) for j in (4, 5, 6, 7)]
            for k, frac in enumerate(np.linspace(0.12, 0.88, 6)):
                left = (lerp(front[0][0], front[3][0], frac),
                        lerp(front[0][1], front[3][1], frac))
                rightp = (lerp(front[1][0], front[2][0], frac),
                          lerp(front[1][1], front[2][1], frac))
                band = 0.72 + 0.55 * math.exp(-((frac - 0.68) ** 2) / 0.025)
                bc = tuple(int(min(255, c * band)) for c in col)
                d.line([left, rightp], fill=bc + (int(alpha * 0.52),), width=5)
            # bright top edge
            d.line([front[3], front[2]], fill=(255, 246, 205, alpha), width=4)
    glow = layer.filter(ImageFilter.GaussianBlur(22))
    frame.alpha_composite(glow)
    frame.alpha_composite(glow)
    frame.alpha_composite(layer)
    return centers

# ---------------------------------------------------------------- dragon stream
DRAGON_S = np.linspace(0, 1, 1050)
DRAGON_RAND = np.random.default_rng(88).normal(0, 0.018, (1050, 3))

def draw_dragon(base, glow, t, eye, right, up, fwd):
    if not (25.2 <= t < 67.0):
        return
    vis = win(t, 25.2, 67.0, 1.4, 1.4)
    if vis <= 0.01:
        return
    stage_float = np.clip((t - 26) / (40 / 6), 0, 5.999)
    stage = int(stage_float)
    local = stage_float - stage
    prev_y = -0.92 if stage == 0 else LINE_Y[stage - 1]
    head_y = lerp(prev_y, LINE_Y[stage] + 0.10, ease_io(np.clip(local / 0.34, 0, 1)))
    # flowing particles along a helix; phase moves upward
    s = (DRAGON_S + t * 0.055) % 1.0
    order = np.argsort(s)
    s = s[order]
    ang = s * math.pi * 5.2 - t * 2.0
    radius = 0.94 + 0.07 * np.sin(s * math.pi * 3 + t * 1.4)
    y = -0.92 + s * (head_y + 0.92)
    pts = np.stack([radius * np.cos(ang), y, radius * np.sin(ang)], axis=1)
    pts = pts + DRAGON_RAND[order]
    pts = transform_group(pts, t)
    strength = 0.45 + stage * 0.13
    if stage == 5:
        strength *= 0.72 + 0.18 * math.sin(t * 5.0)
    fade = (0.25 + 0.75 * s) * vis * strength
    warm = np.array([0.55, 0.85, 0.45], np.float32)
    white = np.array([1.0, 0.88, 0.55], np.float32)
    cols = (warm[None, :] * (1 - s[:, None]) + white[None, :] * s[:, None]) * fade[:, None]
    if stage == 5:
        cols[:, 1] *= 0.62
        cols[:, 2] *= 0.45
    splat_pts(base, glow, pts, cols.astype(np.float32), eye, right, up, fwd,
              base_w=0.72, glow_w=0.62)
    # dragon head: bright orb + small crown sparks at helix top
    head_ang = math.pi * 5.2 - t * 2.0
    head = np.array([[0.94 * math.cos(head_ang), head_y,
                      0.94 * math.sin(head_ang)]])
    head = transform_group(head, t)
    splat_pts(base, glow, head,
              np.array([[1.25, 1.02, 0.55]], np.float32) * vis * (1.2 + stage * 0.18),
              eye, right, up, fwd, base_w=1.5, glow_w=1.7)
    sparks = []
    for k in range(26):
        a = k / 26 * 2 * math.pi + t * 2.4
        sparks.append(head[0] + np.array([0.10 * math.cos(a),
                                          0.07 * math.sin(a * 2),
                                          0.10 * math.sin(a)]))
    splat_pts(base, glow, np.array(sparks),
              np.tile(np.array([1.0, 0.82, 0.42], np.float32), (26, 1)) * vis,
              eye, right, up, fwd, base_w=0.8, glow_w=0.8)

# ---------------------------------------------------------------- overlays
def card(d, box, alpha, fill=(7, 13, 32), border=GOLD, width=2, radius=24):
    if alpha <= 0:
        return
    d.rounded_rectangle(box, radius=radius, fill=fill + (int(alpha * 0.72),),
                        outline=border + (int(alpha * 0.82),), width=width)

def draw_wuxing_ring(d, t):
    vis = win(t, 10.5, 17.6, 1.2, 1.0)
    if vis <= 0.01:
        return
    cx, cy, R = 812, 1195, 104
    alpha = int(255 * vis)
    d.ellipse([cx-R, cy-R, cx+R, cy+R], outline=(190, 170, 120, int(alpha*0.45)), width=2)
    elems = [
        ("木", (92, 205, 126)), ("火", (255, 112, 82)),
        ("土", (218, 178, 105)), ("金", (255, 214, 112)),
        ("水", (92, 156, 255)),
    ]
    pts = []
    for i, (name, col) in enumerate(elems):
        a = -math.pi/2 + i * 2*math.pi/5 + t*0.05
        x, y = cx + R*math.cos(a), cy + R*math.sin(a)
        pts.append((x, y))
    for i in range(5):
        d.line([pts[i], pts[(i+1) % 5]], fill=(170, 160, 125, int(alpha*0.35)), width=2)
    for i, ((name, col), (x, y)) in enumerate(zip(elems, pts)):
        hot = name == "水"
        r = 43 if hot else 34
        if hot:
            d.ellipse([x-r-13, y-r-13, x+r+13, y+r+13],
                      fill=(255, 190, 80, int(alpha*0.20)))
        d.ellipse([x-r, y-r, x+r, y+r], fill=(8, 14, 34, int(alpha*0.88)),
                  outline=col + (alpha,), width=3 if hot else 2)
        draw_text(d, (x, y), name, 42 if hot else 34, col, bold=hot, alpha=alpha)
    draw_text(d, (cx, cy), "五行", 30, (225, 232, 245), alpha=int(alpha*0.9), spacing=4)

def draw_info_segment(d, t):
    vis = win(t, 10.5, 17.6, 1.2, 1.0)
    if vis > 0.01:
        a = int(255 * vis)
        x = 718
        draw_text(d, (x, 650), "五行属性", 31, (190, 202, 226), anchor='lm',
                  alpha=int(a*0.88), spacing=4)
        draw_text(d, (x, 725), "上坎属水", 62, (255, 222, 145), bold=True,
                  anchor='lm', alpha=a, spacing=5)
        draw_text(d, (x, 805), "下震属木 · 雷", 38, CREAM, anchor='lm', alpha=a, spacing=3)
        draw_text(d, (x, 875), "象 · 云雷 草木初生", 34, (226, 233, 246),
                  anchor='lm', alpha=a, spacing=2)
        d.line([(x, 925), (x+250, 925)], fill=GOLD + (int(a*0.65),), width=2)
    # 卦辞 two lines
    lines = [(17.6, "元亨利贞", "开头虽难，守正终能通达"),
             (21.4, "勿用有攸往，利建侯", "不急远行，先立根基聚人心")]
    for a, main, sub in lines:
        appear = smooth(a, a+1.1, t) * (1 - smooth(25.0, 26.0, t))
        if appear <= 0.01:
            continue
        y0 = 1300 if a < 20 else 1455
        box = [90, y0, 990, y0+135]
        card(d, box, int(255*appear))
        size = 56 if len(main) <= 10 else 48
        draw_text(d, (W/2, y0+46), main, size, (255, 224, 150), bold=True,
                  alpha=int(255*appear), spacing=6)
        draw_text(d, (W/2, y0+102), sub, 34, CREAM,
                  alpha=int(255*appear), spacing=4)
    if 17.4 <= t < 26:
        vis2 = win(t, 17.4, 26.0, 1.0, 0.8)
        draw_text(d, (W/2, 1215), "卦辞", 38, GOLD, alpha=int(255*vis2), spacing=12)

def draw_stage_card(d, t, centers):
    if not (26 <= t < 66):
        return
    stage = min(5, int((t - 26) / (40 / 6)))
    local_t = t - (26 + stage * (40 / 6))
    vis = smooth(0, 0.7, local_t) * (1 - smooth(5.9, 6.67, local_t))
    if vis <= 0.01:
        return
    name, title, meaning = STAGES[stage]
    alpha = int(255 * vis)
    box = [105, 1375, 975, 1585]
    card(d, box, alpha)
    draw_text(d, (165, 1480), name, 54, GOLD, bold=True, anchor='lm', alpha=alpha, spacing=4)
    d.line([(300, 1415), (300, 1545)], fill=GOLD + (int(alpha*0.55),), width=2)
    draw_text(d, (335, 1448), title, 58, CREAM, bold=True, anchor='lm',
              alpha=alpha, spacing=8)
    draw_text(d, (335, 1528), meaning, 38, (224, 232, 246), anchor='lm',
              alpha=alpha, spacing=3)
    # active yao label
    if centers[stage]:
        x, y = centers[stage]
        draw_text(d, (max(92, x-430), y), name, 36, (255, 226, 160),
                  bold=True, alpha=alpha, spacing=3)
        d.line([(max(150, x-385), y), (x-350, y)],
               fill=GOLD + (int(alpha*0.7),), width=2)

def draw_teacher_cards(d, t):
    cards = [
        (66.3, 76.2, "曾仕强先生讲易经", "屯卦重在把握时机",
         "开头不躁进，站稳再出发"),
        (71.0, 76.2, "傅佩荣先生讲易经", "屯卦重在坚韧守正",
         "困顿时不失德行与方向"),
    ]
    for idx, (a, b, head, line1, line2) in enumerate(cards):
        vis = win(t, a, b, 1.3, 1.0)
        if vis <= 0.01:
            continue
        alpha = int(255 * vis)
        y0 = 1085 + idx * 255
        box = [100, y0, 980, y0 + 215]
        card(d, box, alpha)
        draw_text(d, (145, y0+48), head, 34, GOLD, anchor='lm', alpha=alpha, spacing=4)
        draw_text(d, (145, y0+112), line1, 46, CREAM, bold=True, anchor='lm',
                  alpha=alpha, spacing=4)
        draw_text(d, (145, y0+168), line2, 38, (226, 233, 246), anchor='lm',
                  alpha=alpha, spacing=3)

def draw_64_grid(d, t):
    vis = win(t, 85.8, 90.5, 1.2, 0.3)
    if vis <= 0.01:
        return
    x0, y0, cw, ch = 92, 455, 112, 132
    for idx in range(64):
        col, row = idx % 8, idx // 8
        cx = x0 + col*cw + cw/2
        cy = y0 + row*ch + ch/2
        hot = idx == 2
        alpha = int((235 if hot else 48) * vis)
        if hot:
            d.rounded_rectangle([cx-52, cy-58, cx+52, cy+58], radius=16,
                                fill=(70, 52, 22, int(150*vis)),
                                outline=(255, 214, 120, alpha), width=3)
            draw_text(d, (cx, cy-82), "屯", 34, (255, 226, 160), bold=True, alpha=alpha)
        # binary lines: Qian all yang; others deterministic combinations
        bits = [1,0,0,0,1,0] if hot else ([1]*6 if idx == 0 else [((idx >> k) & 1) for k in range(6)])
        for li, yang in enumerate(bits):
            yy = cy + 34 - li*13.6
            colr = (255, 220, 145, alpha) if hot else (150, 175, 220, alpha)
            if yang:
                d.line([(cx-27, yy), (cx+27, yy)], fill=colr, width=5 if hot else 3)
            else:
                d.line([(cx-27, yy), (cx-7, yy)], fill=colr, width=3)
                d.line([(cx+7, yy), (cx+27, yy)], fill=colr, width=3)


def draw_quotes(d, t):
    quotes = [
        (76.5, 79.5, "合抱之木，生于毫末", "——《老子》第六十四章"),
        (79.5, 82.5, "千里之行，始于足下", "——《老子》第六十四章"),
        (82.5, 85.8, "天行健，君子以自强不息", "——《周易·乾卦·象传》"),
    ]
    for a, b, main, src in quotes:
        vis = smooth(a, a+0.6, t) * (1 - smooth(b-0.5, b, t))
        if vis <= 0.01: continue
        alpha = int(255*vis)
        box = [70, 1150, 1010, 1420]
        card(d, box, alpha)
        draw_text(d, (W/2, 1215), "经典语录 · 给你能量", 32, GOLD, alpha=alpha, spacing=6)
        size = 62 if len(main) <= 10 else 54
        draw_text(d, (W/2, 1305), main, size, (255, 224, 150), bold=True, alpha=alpha, spacing=5)
        draw_text(d, (W/2, 1372), src, 34, CREAM, alpha=alpha, spacing=3)

# ---------------------------------------------------------------- frame
def render_frame(t):
    eye, right, up, fwd = camera(t)
    az = math.degrees(math.atan2(eye[0], eye[2]))
    base = np.roll(NEBULA, int(az * 0.55), axis=1).copy()
    glow = np.zeros((SH, SW, 3), np.float32)

    sx, sy, z, ok = project(STARS_P, eye, right, up, fwd)
    tw = 0.75 + 0.25 * np.sin(t*1.7 + np.arange(len(sx))*1.37)
    splat(base, sx[ok], sy[ok], STARS_C[ok] * (tw[ok, None] * 0.88), SPLAT2)

    cx, cy, scale, ry, rx = group_params(t)
    # faint taiji behind hexagram
    taiji_vis = 0.34 + 0.30 * win(t, 0, 12, 2, 2) + 0.18 * win(t, 66, 90.5, 2, 0.3)
    pts = rot_z(TAIJI_P.copy(), t*9)
    pts = rot_x(pts, 13)
    pts = pts * (1.18*scale) + np.array([cx, cy, -0.62])
    cols = (np.array([0.24, 0.38, 0.88], np.float32)[None, :] * (1-TAIJI_S[:, None])
            + np.array([1.05, 0.96, 0.76], np.float32)[None, :] * TAIJI_S[:, None]) \
           * (taiji_vis * 0.42)
    splat_pts(base, glow, pts, cols, eye, right, up, fwd, base_w=0.48, glow_w=0.18)
    rim = circle_pts([0, 0, -0.62], 0.94*scale, 300, 'xy')
    rim = rot_x(rim, 13) + np.array([cx, cy, 0])
    splat_pts(base, glow, rim, np.array([0.82, 0.65, 0.36], np.float32)*taiji_vis*0.65,
              eye, right, up, fwd)
    # orbit rings
    for rr, tilt, inten, phase in [(1.22, 18, 0.30, t*0.10), (1.38, -12, 0.18, -t*0.07)]:
        ring = circle_pts([cx, cy, -0.05], rr*scale, 340, 'xz',
                          phase=phase, tilt_x=math.radians(tilt))
        splat_pts(base, glow, ring,
                  np.array([0.55, 0.62, 0.95], np.float32)*inten,
                  eye, right, up, fwd)
    # opening converging particles toward six lines
    if t < 9:
        conv = smooth(0.3, 6.8, t)
        rng = np.random.default_rng(123)
        n = 850
        ang = rng.uniform(0, 2*math.pi, n)
        rad = rng.uniform(1.5, 3.2, n)
        src = np.stack([rad*np.cos(ang+t*0.18), rad*np.sin(ang+t*0.18)*0.78,
                        rng.uniform(-0.8, 0.8, n)], axis=1)
        line_idx = rng.integers(0, 6, n)
        dst_local = np.stack([rng.uniform(-0.68, 0.68, n), LINE_Y[line_idx],
                              rng.uniform(-0.06, 0.06, n)], axis=1)
        dst = transform_group(dst_local, t)
        pos = src*(1-ease_io(conv)) + dst*ease_io(conv)
        splat_pts(base, glow, pos,
                  np.tile(np.array([0.95, 0.80, 0.48], np.float32), (n, 1))
                  * (0.55*(1-conv*0.55)),
                  eye, right, up, fwd)

    draw_dragon(base, glow, t, eye, right, up, fwd)

    # bloom + tonemap
    glow_u8 = Image.fromarray(np.clip(glow*255, 0, 255).astype(np.uint8))
    bloom = glow_u8.resize((SW//2, SH//2), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5))
    bloom = bloom.resize((SW, SH), Image.BILINEAR)
    base = base + glow*0.88 + np.asarray(bloom, np.float32)/255.0*0.88
    img = 1.0 - np.exp(-base*1.58)
    img = np.clip(img, 0, 1)**0.92
    frame = Image.fromarray((img*255).astype(np.uint8)).convert('RGBA').resize((W, H), Image.BILINEAR)
    d = ImageDraw.Draw(frame, 'RGBA')

    draw_64_grid(d, t)
    centers = draw_hexagram(frame, t, eye, right, up, fwd)
    d = ImageDraw.Draw(frame, 'RGBA')

    # badge
    ba = int(235 * smooth(0.8, 2.2, t))
    if ba > 0:
        d.line([(64, 86), (150, 86)], fill=GOLD+(ba,), width=2)
        draw_text(d, (64, 116), '周易六十四卦 · 屯卦', 34, GOLD, anchor='lm',
                  alpha=ba, spacing=3)
        draw_text(d, (64, 158), '第 三 集', 26, (200, 212, 235), anchor='lm',
                  alpha=int(ba*0.82), spacing=8)

    # opening title
    ta = smooth(1.6, 3.2, t) * (1 - smooth(8.4, 9.8, t))
    if ta > 0.02:
        alpha = int(255*ta)
        draw_text(d, (W/2, 330), '周易六十四卦', 96, CREAM, bold=True,
                  alpha=alpha, spacing=18)
        d.line([(W/2-185, 410), (W/2+185, 410)],
               fill=GOLD+(int(alpha*0.85),), width=2)
        draw_text(d, (W/2, 472), '第三集 · 屯卦', 52, GOLD, alpha=alpha, spacing=12)

    # section cards
    cards = [(10.6, 14.2, '卦象与五行'), (26.4, 30.2, '六爻看人生'),
             (66.4, 70.2, '老师这样讲')]
    for a, b, txt in cards:
        vis = smooth(a, a+1.0, t) * (1 - smooth(b-0.7, b, t))
        if vis > 0.02:
            draw_text(d, (W/2, 292), txt, 68, CREAM, bold=True,
                      alpha=int(255*vis), spacing=16)
            d.line([(W/2-105, 345), (W/2+105, 345)],
                   fill=GOLD+(int(205*vis),), width=2)

    draw_info_segment(d, t)
    draw_wuxing_ring(d, t)
    draw_stage_card(d, t, centers)
    draw_teacher_cards(d, t)
    draw_quotes(d, t)

    # closing
    fa = smooth(87.8, 88.8, t)
    if fa > 0.02:
        draw_text(d, (W/2, 285), '万事开头难', 82, CREAM, bold=True,
                  alpha=int(255*fa), spacing=20)
        draw_text(d, (W/2, 382), '难后是通途', 48, GOLD,
                  alpha=int(255*fa), spacing=12)

    s, alpha_f = subtitle_at(t)
    if s and alpha_f > 0.02:
        alpha = int(255*alpha_f)
        size = 43 if len(s) > 17 else 47
        draw_text(d, (W/2, H-215), s, size, (240, 242, 248), alpha=alpha, spacing=4)
        d.line([(W/2-46, H-262), (W/2+46, H-262)],
               fill=GOLD+(int(alpha*0.8),), width=2)
    fo = smooth(5, 8, t)
    if fo > 0.02:
        draw_text(d, (W/2, H-72), '传统文化科普 · 不构成决策建议', 25,
                  (160, 172, 196), alpha=int(205*fo), spacing=3)
    return frame.convert('RGB')

# ---------------------------------------------------------------- audio
def make_audio(path):
    sr = 44100; n = int(DUR*sr)
    t = np.arange(n)/sr
    audio = np.zeros((n, 2), np.float32)
    sections = [(0,10,130.81),(10,26,146.83),(26,66,164.81),
                (66,80,196.0),(80,90,130.81)]
    for a, b, root in sections:
        i0, i1 = int(a*sr), int(b*sr)
        tt = t[i0:i1]-a
        env = np.minimum(1, tt/2.5)*np.minimum(1, (b-a-tt)/2.5)
        for mult, amp in [(1,0.15),(1.5,0.065),(2,0.085),(2.5,0.032),(3,0.028)]:
            ph = 2*math.pi*root*mult*tt
            audio[i0:i1,0] += amp*env*np.sin(ph)
            audio[i0:i1,1] += amp*env*np.sin(ph*1.0015+0.4)
    for start in np.arange(0.5, 9, 1.55):
        i0 = int(start*sr); L = int(0.5*sr)
        tt = np.arange(L)/sr
        env = np.exp(-tt*7)
        audio[i0:i0+L] += (0.18*env*np.sin(2*math.pi*55*tt))[:, None]
    scale = [261.63,293.66,329.63,392.0,440.0,523.25,587.33,659.25,784.0,880.0]
    events = [(1.2+i*1.05, 3+i) for i in range(6)]
    events += [(10.6,7),(14.2,5)]
    events += [(17.7+i*1.15, 4+i) for i in range(4)]
    events += [(26.4+i*(40/6), 3+i) for i in range(6)]
    events += [(66.5,8),(71.2,7),(76.6,5),(79.6,6),(82.6,8),(86.0,9)]
    for start, idx in events:
        f = scale[idx % len(scale)]
        i0 = int(start*sr); L = int(2.2*sr)
        if i0+L > n: L = n-i0
        tt = np.arange(L)/sr
        env = np.exp(-tt*2.6)*(1-np.exp(-tt*90))
        tone = np.sin(2*math.pi*f*tt) + 0.35*np.sin(2*math.pi*f*2*tt)*np.exp(-tt*5) \
               + 0.12*np.sin(2*math.pi*f*3*tt)*np.exp(-tt*9)
        pan = 0.5+0.3*math.sin(start*1.3)
        audio[i0:i0+L,0] += 0.155*env*tone*(1-pan*0.5)
        audio[i0:i0+L,1] += 0.155*env*tone*(0.5+pan*0.5)
    fade = np.minimum(1, t/1.2)*np.minimum(1, (DUR-t)/2.5)
    audio *= fade[:, None]
    audio = np.tanh(audio*1.15)*0.82
    pcm = (audio*32767).astype(np.int16)
    import wave
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

# ---------------------------------------------------------------- main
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
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg segment failed: {out}')
    print('segment done', out, flush=True)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    here = os.path.dirname(os.path.abspath(__file__))
    if mode == 'test':
        times = [float(x) for x in sys.argv[2:]] or [5,13,20,29,42,56,62,70,76,86]
        for tt in times:
            img = render_frame(tt)
            p = os.path.join(here, f'zhouyi-zhun-test-{tt:05.1f}.png')
            img.save(p); print(p, flush=True)

    elif mode == 'cover':
        SUBTITLES.clear()
        img = render_frame(8.2)
        d = ImageDraw.Draw(img, 'RGBA')
        # bottom slogan band over footer area, same style as ep1 cover
        for yy in range(H-330, H):
            a = int(235 * min(1.0, (yy-(H-330))/130))
            d.line([(0, yy), (W, yy)], fill=(5, 7, 18, a))
        d.line([(W/2-46, H-252), (W/2+46, H-252)], fill=GOLD+(230,), width=2)
        draw_text(d, (W/2, H-190), '水雷屯，万事开头难', 50, (240, 242, 248), alpha=255, spacing=6)
        draw_text(d, (W/2, H-105), '千里之行 · 始于足下', 34, GOLD, alpha=235, spacing=8)
        out = os.path.expanduser('~/workspace/your_files/douyin-heji-covers/cover-zhouyi-03-zhun.jpg')
        os.makedirs(os.path.dirname(out), exist_ok=True)
        img.save(out, quality=94); print('COVER', out)
    elif mode == 'segment':
        render_segment(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    elif mode == 'full':
        seg_dir = os.path.join(here, 'segments_zhouyi_zhun')
        os.makedirs(seg_dir, exist_ok=True)
        bounds = [(0,22.5),(22.5,45),(45,67.5),(67.5,90)]
        procs = []
        for i, (a, b) in enumerate(bounds):
            out = os.path.join(seg_dir, f'seg{i}.mp4')
            procs.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), 'segment',
                 str(a), str(b), out]))
        audio_path = os.path.join(here, 'audio_zhouyi_zhun.wav')
        make_audio(audio_path)
        codes = [p.wait() for p in procs]
        if any(codes):
            raise RuntimeError(f'segment render failed: {codes}')
        lst = os.path.join(seg_dir, 'list.txt')
        with open(lst, 'w') as f:
            for i in range(4): f.write(f"file 'seg{i}.mp4'\n")
        final = os.path.expanduser('~/workspace/your_files/zhouyi-03-zhun.mp4')
        os.makedirs(os.path.dirname(final), exist_ok=True)
        subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',lst,
                        '-i',audio_path,'-c:v','copy','-c:a','aac','-b:a','160k',
                        '-shortest', final], check=True)
        print('FINAL', final)
