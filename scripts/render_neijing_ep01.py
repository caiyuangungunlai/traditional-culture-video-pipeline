#!/usr/bin/env python3
"""倪海厦黄帝内经第一集《上古天真》— Acu361 真实人体/经络数据
(CC BY-SA 4.0) + 二十八星宿宇宙场景。全息 3D 人体、太极、阴阳日月、
四时流转与高能量光波。1080x1920 30fps 90s."""
import math, os, sys, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1080, 1920
SW, SH = 540, 960          # 3D layers rendered half-res, upscaled (soft hologram)
FPS = 30
DUR = 90.0
SERIF = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc"
SERIF_B = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
GOLD = (212, 175, 106)
INK = (6, 10, 26)

rng = np.random.default_rng(20261214)

# ---------------------------------------------------------------- Acu361 data
# Real data (user-approved download): Acu361 v1.0.1, CC BY-SA 4.0.
# data/acu361/{skin.glb, points.json, meridians.json} — Z-Anatomy body,
# 670 acupoint positions, 14 meridian surface polylines. Units mm,
# +x body-left, +y up (soles y=0), +z anterior. Scaled to meters here.
import json, struct
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'acu361')
SCALE = 0.001

def _load_glb_skin():
    data = open(os.path.join(DATA_DIR, 'skin.glb'), 'rb').read()
    assert data[:4] == b'glTF'
    clen, _ = struct.unpack('<II', data[12:20])
    gltf = json.loads(data[20:20+clen])
    off = 20 + clen
    blen, _ = struct.unpack('<II', data[off:off+8])
    binchunk = data[off+8:off+8+blen]
    def accessor(i):
        acc = gltf['accessors'][i]; bv = gltf['bufferViews'][acc['bufferView']]
        comp = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[acc['componentType']]
        ncomp = {'SCALAR':1,'VEC2':2,'VEC3':3}[acc['type']]
        start = bv.get('byteOffset',0) + acc.get('byteOffset',0)
        arr = np.frombuffer(binchunk, dtype=comp, count=acc['count']*ncomp, offset=start)
        return arr.reshape(acc['count'], ncomp)
    prim = gltf['meshes'][0]['primitives'][0]
    pos = accessor(prim['attributes']['POSITION']).astype(np.float64)
    nrm = accessor(prim['attributes']['NORMAL']).astype(np.float64)
    idx = accessor(prim['indices']).reshape(-1,3).astype(np.int64)
    return pos*SCALE, nrm, idx

SKIN_V, SKIN_N, SKIN_F = _load_glb_skin()
from scipy.spatial import cKDTree
_SKIN_TREE = cKDTree(SKIN_V)

def _surface_normals(pts):
    _, ii = _SKIN_TREE.query(pts)
    n = SKIN_N[ii].copy()
    ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln==0] = 1
    return (n/ln).astype(np.float32)

def build_body_points(n_samples=210000):
    """Area-weighted surface sampling of the real skin mesh."""
    v0, v1, v2 = SKIN_V[SKIN_F[:,0]], SKIN_V[SKIN_F[:,1]], SKIN_V[SKIN_F[:,2]]
    area = 0.5*np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1)
    p = area/area.sum()
    tri = rng.choice(len(SKIN_F), size=n_samples, p=p)
    r1 = np.sqrt(rng.uniform(0,1,n_samples))[:,None]
    r2 = rng.uniform(0,1,n_samples)[:,None]
    a, b, c = 1-r1, r1*(1-r2), r1*r2
    P = a*v0[tri] + b*v1[tri] + c*v2[tri]
    N = a*SKIN_N[SKIN_F[tri,0]] + b*SKIN_N[SKIN_F[tri,1]] + c*SKIN_N[SKIN_F[tri,2]]
    ln = np.linalg.norm(N, axis=1, keepdims=True); ln[ln==0] = 1
    return P.astype(np.float32), (N/ln).astype(np.float32)

# meridian code -> (Chinese name, color, organ)
MERIDIAN_META = {
 'CV': ('任脉', (255,205,110), None),
 'GV': ('督脉', (255,180,90), None),
 'LU': ('手太阴肺经', (170,220,255), '肺'),
 'LI': ('手阳明大肠经', (200,225,190), '大肠'),
 'ST': ('足阳明胃经', (255,214,140), '胃'),
 'SP': ('足太阴脾经', (255,190,120), '脾'),
 'HT': ('手少阴心经', (255,130,130), '心'),
 'SI': ('手太阳小肠经', (255,160,150), '小肠'),
 'BL': ('足太阳膀胱经', (140,180,255), '膀胱'),
 'KI': ('足少阴肾经', (120,160,255), '肾'),
 'PC': ('手厥阴心包经', (255,150,190), '心包'),
 'TE': ('手少阳三焦经', (190,170,255), '三焦'),
 'GB': ('足少阳胆经', (130,235,170), '胆'),
 'LR': ('足厥阴肝经', (110,230,150), '肝'),
}
ZIWU = [('足少阳胆经','子'),('足厥阴肝经','丑'),('手太阴肺经','寅'),
        ('手阳明大肠经','卯'),('足阳明胃经','辰'),('足太阴脾经','巳'),
        ('手少阴心经','午'),('手太阳小肠经','未'),('足太阳膀胱经','申'),
        ('足少阴肾经','酉'),('手厥阴心包经','戌'),('手少阳三焦经','亥')]

def build_meridians():
    raw = json.load(open(os.path.join(DATA_DIR,'meridians.json')))['meridians']
    out = {}
    for code, (name, color, organ) in MERIDIAN_META.items():
        polylines = []
        for side, segs in raw[code]['lines'].items():
            for seg in segs:
                pts = np.array(seg['points'], np.float64)*SCALE
                if len(pts) < 2: continue
                # densify to ~2.2mm spacing for smooth glow
                d = np.linalg.norm(np.diff(pts,axis=0),axis=1)
                cum = np.concatenate([[0],np.cumsum(d)])
                n = max(2,int(cum[-1]/0.0022))
                s = np.linspace(0,cum[-1],n)
                dense = np.stack([np.interp(s,cum,pts[:,k]) for k in range(3)],axis=1)
                polylines.append((dense.astype(np.float32), _surface_normals(dense)))
        out[name] = dict(color=np.array(color,float)/255.0, lines=polylines, organ=organ)
    return out

_POINTS = json.load(open(os.path.join(DATA_DIR,'points.json')))['points']
def _point_pos(name_zh, side='L'):
    hits = [x for x in _POINTS if x['name_zh']==name_zh and x['side'] in (side,'M')]
    x = hits[0]
    return np.array(x['pos'], np.float64)*SCALE

ACUPOINT_NAMES = ['膻中','神阙','关元','大椎','命门','百会',
                  '合谷','内关','足三里','太冲','太溪','阳陵泉']

# ---------------------------------------------------------------- renderer
QUADRANTS = [
 dict(name='东方青龙', element='木', organ='肝胆', color=(0.35,0.95,0.55),
      mansions='角亢氐房心尾箕', meridians=['足厥阴肝经','足少阳胆经'],
      target=_point_pos('期门')),
 dict(name='南方朱雀', element='火', organ='心与小肠', color=(1.0,0.42,0.38),
      mansions='井鬼柳星张翼轸', meridians=['手少阴心经','手太阳小肠经'],
      target=_point_pos('膻中')),
 dict(name='西方白虎', element='金', organ='肺与大肠', color=(0.98,0.88,0.62),
      mansions='奎娄胃昴毕觜参', meridians=['手太阴肺经','手阳明大肠经'],
      target=_point_pos('中府')),
 dict(name='北方玄武', element='水', organ='肾与膀胱', color=(0.42,0.62,1.0),
      mansions='斗牛女虚危室壁', meridians=['足少阴肾经','足太阳膀胱经'],
      target=_point_pos('肾俞')),
]
RING_R = 0.84; RING_TILT = math.radians(24); RING_Y = 1.02

def mansion_positions():
    """28 mansions on tilted ring; quadrant centers at E(+x) S(+z) W(-x) N(-z)."""
    pos = []
    for qi in range(4):
        center = qi*math.pi/2   # azimuth in xz: 0=+x east, 90=+z south(front)
        for j in range(7):
            a = center + (j-3)*(math.pi/2/7.6)
            x = RING_R*math.cos(a); z = RING_R*math.sin(a)
            y = RING_Y + math.sin(a)*math.tan(RING_TILT)*RING_R*0.55
            pos.append((np.array([x,y,z]), qi, j))
    return pos

MANSIONS = mansion_positions()

# starfield (world sphere shell)
def make_stars(n=2600):
    d = rng.normal(size=(n,3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = rng.uniform(7, 16, n)[:,None]
    p = d*r + np.array([0,1.0,0])
    b = rng.uniform(0.25, 1.0, n)**2
    tint = rng.uniform(0, 1, n)
    col = np.stack([0.75+0.25*tint, 0.82+0.12*tint, np.ones(n)], axis=1)
    return p.astype(np.float32), (col*b[:,None]).astype(np.float32)
STARS_P, STARS_C = make_stars()

def smooth(a, b, x):
    x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)
def ease_io(x):
    x = np.clip(x,0,1); return x*x*(3-2*x)
def lerp(a,b,x): return a+(b-a)*x

def camera(t):
    """azimuth deg, elevation deg, radius, target y — cinematic keyframes"""
    keys = [  # t, az, el, radius, ty — grander, faster majestic moves
        (0,  -52, 19, 6.7, 1.08), (6,  -20, 13, 4.95, 1.02),
        (12,   6, 10, 4.25, 1.00), (20,  40,  8, 4.00, 0.99),
        (30,  14, 12, 4.30, 1.00), (38,  76, 10, 3.82, 0.98),
        (46, 146, 13, 3.92, 0.98), (52, 188, 10, 4.18, 1.00),
        (58, 240, 12, 3.95, 0.99), (64, 294,  9, 3.92, 0.99),
        (70, 340, 12, 4.12, 1.00), (74, 362, 14, 4.38, 1.01),
        (82, 388, 17, 5.18, 1.04), (90, 410, 14, 5.72, 1.05)]
    ts = np.array([k[0] for k in keys], float)
    vals = []
    for i in range(1,5):
        vs = np.array([k[i] for k in keys], float)
        # smooth interp via cosine between segments
        j = np.searchsorted(ts, t) - 1; j = int(np.clip(j, 0, len(ts)-2))
        x = ease_io((t-ts[j])/(ts[j+1]-ts[j]))
        vals.append(lerp(vs[j], vs[j+1], x))
    az, el, rad, ty = vals
    azr, elr = math.radians(az), math.radians(el)
    target = np.array([0.0, ty, 0.0])
    eye = target + rad*np.array([math.sin(azr)*math.cos(elr), math.sin(elr),
                                 math.cos(azr)*math.cos(elr)])
    fwd = target-eye; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0,1,0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return eye, right, up, fwd, target

FOCAL = (SH/2) / math.tan(math.radians(21))   # ~42deg vertical fov at half res

def project(pts, eye, right, up, fwd):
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
    """additive splat; img HxWx3 float32, col Nx3"""
    xi = np.round(sx).astype(np.int32); yi = np.round(sy).astype(np.int32)
    for dx, dy, w in kernel:
        x = xi+dx; y = yi+dy
        m = (x>=0)&(x<SW)&(y>=0)&(y<SH)
        if not m.any(): continue
        idx = y[m]*SW + x[m]
        np.add.at(img.reshape(-1,3), idx, col[m]*w)

def line_points(a, b, step_px=1.6):
    d = math.hypot(b[0]-a[0], b[1]-a[1])
    n = max(2, int(d/step_px))
    s = np.linspace(0,1,n)[:,None]
    return a[None,:]*(1-s) + b[None,:]*s

# background nebula (precomputed at half res, two parallax layers)
def make_nebula(seed, blobs, base):
    r = np.random.default_rng(seed)
    img = np.zeros((SH,SW,3), np.float32)
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    for _ in range(blobs):
        cx, cy = r.uniform(0,SW), r.uniform(0,SH)
        sx, sy = r.uniform(90,300), r.uniform(70,240)
        hue = r.uniform(0,1)
        col = np.array([0.10+0.16*hue, 0.10+0.10*(1-hue), 0.30+0.22*(1-hue)])
        g = np.exp(-(((xx-cx)/sx)**2 + ((yy-cy)/sy)**2))
        img += g[:,:,None]*col[None,None,:]*r.uniform(0.10,0.30)
    img += np.array(base, np.float32)[None,None,:]
    # vertical gradient darker at bottom
    grad = np.linspace(1.0, 0.45, SH, dtype=np.float32)[:,None,None]
    return img*grad
NEBULA = make_nebula(7, 26, (0.006,0.010,0.030))*0.42
NEBULA = np.concatenate([NEBULA, NEBULA[:,::-1]], axis=1)  # mirror-tile, no seam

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
        # manual letter-spaced centered text
        widths = [d.textlength(c, font=f) for c in text]
        total = sum(widths) + spacing*(len(text)-1)
        if anchor.startswith('l'): x = xy[0]
        elif anchor.startswith('r'): x = xy[0]-total
        else: x = xy[0]-total/2
        y = xy[1]
        for c, wch in zip(text, widths):
            if shadow: d.text((x+2,y+2), c, font=f, fill=(0,0,0,alpha//2), anchor='lm')
            d.text((x,y), c, font=f, fill=color+(alpha,), anchor='lm')
            x += wch+spacing
        return
    if shadow:
        d.text((xy[0]+2,xy[1]+2), text, font=f, fill=(0,0,0,alpha//2), anchor=anchor)
    d.text(xy, text, font=f, fill=color+(alpha,), anchor=anchor)

# ---------------------------------------------------------------- timeline
BODY_P, BODY_N = build_body_points()
BODY_NOISE = rng.uniform(0.80, 1.12, len(BODY_P)).astype(np.float32)
# soft garment mask over pelvic front (Douyin-safe), smooth falloff
_py, _px, _pz = BODY_P[:,1], np.abs(BODY_P[:,0]), BODY_P[:,2]
_mask = (np.clip((_py-0.66)/0.07,0,1)*np.clip((1.04-_py)/0.07,0,1)
         * np.clip((0.135-_px)/0.045,0,1) * np.clip((_pz+0.02)/0.04,0,1))
BODY_MASK = (1.0 - 0.97*_mask).astype(np.float32)
MER = build_meridians()
ACU_P = {}
for nm in ACUPOINT_NAMES:
    p = _point_pos(nm)
    nr = _surface_normals(p[None,:])[0].astype(np.float64)
    ACU_P[nm] = (p + nr*0.004, nr)

# twinkle nodes along all meridians
NODE_P = np.array([x['pos'] for x in _POINTS], np.float64)*SCALE
NODE_P = (NODE_P + _surface_normals(NODE_P)*0.003).astype(np.float32)
NODE_PHASE = rng.uniform(0, 6.28, len(NODE_P))

# Four seasons reuse quadrant order: spring/east, summer/south,
# autumn/west, winter/north.
QUAD_T = [(52.0,57.5),(57.5,63.0),(63.0,68.5),(68.5,74.0)]
CENTER_T = (74.0, 76.0)
SEASONS = [
    dict(name='春生', sub='东方青龙 · 肝胆之气生发'),
    dict(name='夏长', sub='南方朱雀 · 心与小肠之气长'),
    dict(name='秋收', sub='西方白虎 · 肺与大肠之气收'),
    dict(name='冬藏', sub='北方玄武 · 肾与膀胱之气藏'),
]

def meridian_intensity(name, t):
    """High-energy but legible meridian glow, 0..~1.35."""
    # Opening: all meridians flare as the body materializes.
    lvl = 0.18*smooth(4.0, 8.0, t)
    lvl = max(lvl, 1.22*smooth(5.2, 7.4, t)*(1.0-0.62*smooth(10.5, 13.0, t)))
    # Dialogue: a calm living network, Ren/Du slightly stronger.
    lvl = max(lvl, (0.58 if name in ('任脉','督脉') else 0.38)
              * smooth(12.0, 15.0, t)*(1.0-smooth(29.0, 31.0, t)))
    # Yin-yang: rhythmic pulse with sun/moon.
    pulse = 0.72 + 0.34*math.sin((t-30.0)*2.35 + (0.0 if name != '督脉' else math.pi))
    lvl = max(lvl, pulse*smooth(30.0, 33.0, t)*(1.0-smooth(50.5, 52.5, t)))
    # Seasons: corresponding pair blazes, rest remains a faint network.
    if 52.0 <= t < 74.0:
        lvl = max(lvl, 0.30)
        for qi, q in enumerate(QUADRANTS):
            if name in q['meridians']:
                a, b = QUAD_T[qi]
                lvl = max(lvl, 1.28*smooth(a, a+1.1, t)
                          *(1.0-0.76*smooth(b-0.4, b+1.2, t)))
        if name in ('足阳明胃经','足太阴脾经'):
            lvl = max(lvl, 0.48)
    # Finale: complete golden network breathing in unison.
    if t >= 74.0:
        lvl = max(lvl, 0.92 + 0.28*math.sin((t-74.0)*2.0))
    return lvl

def active_meridian(t):
    # No single-meridian title cards in this episode; pulses are global.
    return None, None

SUBTITLES = [
 (2.0, 7.0, '黄帝内经 · 中医的源头'),
 (7.0, 12.0, '二十八星宿在天 · 经络在身'),
 (12.5, 18.0, '黄帝问岐伯：上古之人，春秋皆度百岁'),
 (18.0, 24.0, '今时之人，年半百而动作皆衰'),
 (24.0, 30.0, '岐伯答：上古之人，其知道者'),
 (30.5, 37.0, '法于阴阳 · 和于术数'),
 (37.0, 44.5, '食饮有节 · 起居有常'),
 (44.5, 52.0, '不妄作劳 · 故能形与神俱'),
 (52.0, 57.5, '春生 · 东方青龙应肝胆'),
 (57.5, 63.0, '夏长 · 南方朱雀应心与小肠'),
 (63.0, 68.5, '秋收 · 西方白虎应肺与大肠'),
 (68.5, 74.0, '冬藏 · 北方玄武应肾与膀胱'),
 (74.0, 80.0, '人与天地相应 · 顺四时而养'),
 (80.0, 85.5, '尽终其天年 · 度百岁乃去'),
 (85.5, 90.0, '下一集 · 四气调神'),
]

def subtitle_at(t):
    for a, b, s in SUBTITLES:
        if a <= t < b:
            alpha = smooth(a, a+0.6, t) * (1 - smooth(b-0.5, b, t))
            return s, alpha
    return None, 0

# ---------------------------------------------------------- episode effects
# Dialogue orbs / sun / moon: Fibonacci sphere shells.
def _sphere_points(n=1000):
    i=np.arange(n)+0.5
    phi=np.arccos(1-2*i/n); theta=np.pi*(1+5**0.5)*i
    return np.stack([np.cos(theta)*np.sin(phi),np.cos(phi),
                     np.sin(theta)*np.sin(phi)],axis=1).astype(np.float32)
ORB_P=_sphere_points(1100)
# Taiji disc points in local xy, classified into light/dark halves.
_txy=[]
while len(_txy)<12000:
    cand=rng.uniform(-0.78,0.78,(16000,2))
    _txy.extend(cand[np.sum(cand*cand,axis=1)<=0.78**2].tolist())
TAIJI_XY=np.array(_txy[:12000],np.float32)
_tx,_ty=TAIJI_XY[:,0],TAIJI_XY[:,1]
TAIJI_LIGHT=np.where((_tx*_tx+(_ty-0.39)**2)<0.39**2,1.0,
             np.where((_tx*_tx+(_ty+0.39)**2)<0.39**2,0.0,
                      (_tx<0).astype(np.float32)))
# Opening star convergence: outer shell -> mansion ring / body aura.
_cdir=rng.normal(size=(1500,3)); _cdir/=np.linalg.norm(_cdir,axis=1,keepdims=True)
CONVERGE_FROM=(_cdir*rng.uniform(2.8,5.2,(1500,1))+np.array([0,1.0,0])).astype(np.float32)
_mansion_arr=np.array([m[0] for m in MANSIONS],np.float32)
CONVERGE_TO=_mansion_arr[rng.integers(0,28,1500)]+rng.normal(0,0.025,(1500,3)).astype(np.float32)
_yy,_xx=np.mgrid[0:SH,0:SW].astype(np.float32)
RADIAL=np.exp(-(((_xx-SW/2)/330.0)**2+((_yy-SH*0.47)/520.0)**2)).astype(np.float32)
XGRAD=(_xx/SW).astype(np.float32)
WAVE_EVENTS=[5.8,12.0,30.0,52.0,57.5,63.0,68.5,74.0,82.0]

def splat_orb(glow, base, center, radius, color, intensity, eye,right,up,fwd):
    pts=center[None,:]+ORB_P*radius
    sx,sy,z,ok=project(pts,eye,right,up,fwd)
    if not ok.any(): return
    facing=np.clip(-(ORB_P@fwd),0,1)
    c=np.array(color,np.float32)[None,:]*(intensity*(0.12+0.88*facing))[:,None]
    splat(glow,sx[ok],sy[ok],c[ok]*0.55,SPLAT2)
    splat(base,sx[ok],sy[ok],c[ok]*0.75,SPLAT2)

# ---------------------------------------------------------------- frame
def render_frame(t):
    eye, right, up, fwd, target = camera(t)
    az = math.degrees(math.atan2(eye[0], eye[2]))
    base = np.roll(NEBULA, int(az*0.55), axis=1)[:, :SW].copy()
    glow = np.zeros((SH,SW,3), np.float32)
    # Atmospheric color: yin-yang day/night sweep, then four-season washes.
    yy_vis = smooth(30.0,33.0,t)*(1.0-smooth(50.5,52.5,t))
    if yy_vis > 0.01:
        sweep = np.clip(0.5+0.75*np.sin((XGRAD*2.2-(t-30.0)*0.34)*math.pi),0,1)
        base += (RADIAL*sweep*yy_vis*0.16)[:,:,None]*np.array([1.0,0.72,0.34],np.float32)
        base += (RADIAL*(1-sweep)*yy_vis*0.10)[:,:,None]*np.array([0.25,0.42,1.0],np.float32)
    for qi,q in enumerate(QUADRANTS):
        a,b = QUAD_T[qi]
        vis = smooth(a,a+1.4,t)*(1.0-smooth(b-0.5,b+1.2,t))
        if vis > 0.01:
            base += (RADIAL*vis*0.115)[:,:,None]*np.array(q['color'],np.float32)
    finale_wash = smooth(74.0,78.0,t)
    if finale_wash > 0.01:
        base += (RADIAL*finale_wash*0.13)[:,:,None]*np.array([1.0,0.80,0.42],np.float32)

    # stars
    sx, sy, z, ok = project(STARS_P, eye, right, up, fwd)
    tw = 0.75 + 0.25*np.sin(t*1.7 + np.arange(len(sx))*1.37)
    splat(base, sx[ok], sy[ok], STARS_C[ok]*(tw[ok,None]*0.85), SPLAT2)

    # Opening: star dust spirals inward and condenses into the mansion ring.
    conv = smooth(0.4, 7.8, t)
    if t < 10.5:
        ang = (1.0-conv)*2.4
        ca,sa = math.cos(ang),math.sin(ang)
        src = CONVERGE_FROM.copy()
        src[:,0],src[:,2] = ca*src[:,0]-sa*src[:,2], sa*src[:,0]+ca*src[:,2]
        pts = src*(1-conv)+CONVERGE_TO*conv
        sx,sy,z,ok = project(pts,eye,right,up,fwd)
        c = np.tile(np.array([1.0,0.86,0.55],np.float32),(len(pts),1))*(0.24*(1.0-smooth(8.0,10.5,t)))
        splat(glow,sx[ok],sy[ok],c[ok],SPLAT2)
    # Majestic energy waves expanding through the cosmos at chapter beats.
    for ev in WAVE_EVENTS:
        age=t-ev
        if 0 <= age < 3.2:
            rr=0.35+age*0.78; alpha=(1-age/3.2)**2
            aa=np.linspace(0,2*math.pi,260)
            for tilt,scale in [(0.32,1.0),(-0.20,0.72)]:
                pts=np.stack([rr*scale*np.cos(aa),1.02+rr*tilt*np.sin(aa),
                              rr*scale*np.sin(aa)],axis=1)
                sx,sy,z,ok=project(pts,eye,right,up,fwd)
                c=np.tile(np.array([1.0,0.80,0.42],np.float32),(len(pts),1))*(0.20*alpha)
                splat(glow,sx[ok],sy[ok],c[ok],SPLAT2)

    # ground disc
    disc_a = np.linspace(0, 2*math.pi, 140)
    for rr, inten in [(0.58,0.30),(0.44,0.16)]:
        ring_pts = np.stack([rr*np.cos(disc_a), np.full(140,0.015),
                             rr*np.sin(disc_a)], axis=1)
        sx, sy, z, ok = project(ring_pts, eye, right, up, fwd)
        splat(glow, sx[ok], sy[ok],
              np.tile(np.array([0.25,0.45,0.85],np.float32)*inten,(ok.sum(),1)), SPLAT2)

    body_alpha = smooth(1.8, 7.2, t)
    # mansion ring
    ring_ignite = smooth(1.0, 8.6, t)
    mansion_screen = []
    for (pos, qi, j) in MANSIONS:
        q = QUADRANTS[qi]
        a, b = QUAD_T[qi]
        local = smooth(a + j*0.28, a + j*0.28 + 0.9, t)
        finale = smooth(74, 79, t)
        inten = ring_ignite*(0.42 + 1.65*local*(1-smooth(b,b+2,t)) + 0.95*finale)
        sx, sy, z, ok = project(pos[None,:], eye, right, up, fwd)
        mansion_screen.append((sx[0], sy[0], z[0], ok[0], qi, j, inten))
        if ok[0]:
            col = np.array(q['color'], np.float32)[None,:] * (1.15*inten)
            splat(glow, sx, sy, col, SPLAT3)
            splat(base, sx, sy, col*1.4 + 0.35*inten, SPLAT2)
    # ring arcs
    arc_pts = []
    for qi in range(4):
        for s in np.linspace(0, 1, 60):
            ang = qi*math.pi/2 + (s-0.5)*(math.pi/2)*0.94
            x = RING_R*math.cos(ang); zz = RING_R*math.sin(ang)
            y = RING_Y + math.sin(ang)*math.tan(RING_TILT)*RING_R*0.55
            arc_pts.append((np.array([x,y,zz]), qi))
    ap = np.stack([p for p,_ in arc_pts])
    sx, sy, z, ok = project(ap, eye, right, up, fwd)
    acol = np.stack([np.array(QUADRANTS[qi]['color'],np.float32) for _,qi in arc_pts])
    splat(glow, sx[ok], sy[ok], acol[ok]*(0.20*ring_ignite), SPLAT2)

    # light strings quadrant -> body target
    for qi, q in enumerate(QUADRANTS):
        a, b = QUAD_T[qi]
        vis = smooth(a+0.8, a+2.2, t) * (1 - smooth(b+0.5, b+2.5, t))
        if vis <= 0.01: continue
        tgt = q['target']
        for (pos, mqi, j) in MANSIONS:
            if mqi != qi: continue
            mid = (pos+tgt)/2 + np.array([0, 0.22, 0])
            s = np.linspace(0,1,64)[:,None]
            curve = (1-s)**2*pos + 2*(1-s)*s*mid + s**2*tgt
            sx, sy, z, ok = project(curve, eye, right, up, fwd)
            fade = (1-s[:,0]*0.55)
            col = np.array(q['color'],np.float32)[None,:]*(0.50*vis*fade[:,None])
            splat(glow, sx[ok], sy[ok], col[ok], SPLAT2)
    # Dialogue: Huangdi and Qibo as two radiant orbs flanking the body.
    dia_vis = smooth(11.5,14.0,t)*(1.0-smooth(28.5,30.5,t))
    if dia_vis > 0.01:
        bob = 0.035*math.sin(t*1.35)
        anchor=np.array([0.0,1.02,0.0])
        orbs = [(anchor-right*0.62+up*(0.40+bob)-fwd*0.05,(1.0,0.78,0.36),'百会'),
                (anchor+right*0.62+up*(0.40-bob)-fwd*0.05,(0.62,0.82,1.0),'膻中')]
        for center,color,target_name in orbs:
            splat_orb(glow,base,center,0.105+0.012*math.sin(t*2.4),color,
                      1.25*dia_vis,eye,right,up,fwd)
            tgt=_point_pos(target_name)
            mid=(center+tgt)/2+np.array([0,0.20,0])
            ss=np.linspace(0,1,90)[:,None]
            curve=(1-ss)**2*center+2*(1-ss)*ss*mid+ss**2*tgt
            sx,sy,z,ok=project(curve,eye,right,up,fwd)
            flow=0.45+0.85*np.exp(-(((ss[:,0]-(t*0.34%1.0))*6.0)**2))
            c=np.array(color,np.float32)[None,:]*(0.34*dia_vis*flow)[:,None]
            splat(glow,sx[ok],sy[ok],c[ok],SPLAT2)
    # Taiji disc billboarded behind the body during yin-yang chapter.
    taiji_vis = smooth(29.5,33.0,t)*(1.0-smooth(50.5,53.0,t))
    taiji_vis = max(taiji_vis, 0.30*smooth(74.0,78.0,t))
    if taiji_vis > 0.01:
        rot=(t-30.0)*0.16; ca,sa=math.cos(rot),math.sin(rot)
        lx=ca*TAIJI_XY[:,0]-sa*TAIJI_XY[:,1]
        ly=sa*TAIJI_XY[:,0]+ca*TAIJI_XY[:,1]
        center=np.array([0.0,1.02,0.0])-fwd*0.72
        pts=center[None,:]+right[None,:]*lx[:,None]+up[None,:]*ly[:,None]
        sx,sy,z,ok=project(pts,eye,right,up,fwd)
        light=TAIJI_LIGHT[:,None]
        c=(light*np.array([1.05,0.86,0.50],np.float32)
           +(1-light)*np.array([0.16,0.38,1.05],np.float32))*(0.17*taiji_vis)
        splat(base,sx[ok],sy[ok],c[ok].astype(np.float32),SPLAT3)
        for ex,ey,ecol in [(0,0.39,(0.16,0.38,1.05)),(0,-0.39,(1.05,0.86,0.50))]:
            rx=ca*ex-sa*ey; ry=sa*ex+ca*ey
            eye_pt=center+right*rx+up*ry
            esx,esy,ez,eok=project(eye_pt[None,:],eye,right,up,fwd)
            if eok[0]:
                splat(glow,np.repeat(esx,36),np.repeat(esy,36),
                      np.tile(np.array(ecol,np.float32),(36,1))*(0.30*taiji_vis),SPLAT3)
        aa=np.linspace(0,2*math.pi,240)
        ring=center[None,:]+right[None,:]*(0.80*np.cos(aa))[:,None]+up[None,:]*(0.80*np.sin(aa))[:,None]
        sx,sy,z,ok=project(ring,eye,right,up,fwd)
        c=np.tile(np.array([1.0,0.82,0.45],np.float32),(len(ring),1))*(0.34*taiji_vis)
        splat(glow,sx[ok],sy[ok],c[ok],SPLAT2)
    # Sun and moon orbiting in opposition.
    sm_vis = smooth(30.0,33.0,t)*(1.0-smooth(50.5,52.5,t))
    if sm_vis > 0.01:
        phase=(t-30.0)*0.42
        for k,(color,rad) in enumerate([((1.0,0.72,0.28),0.085),((0.78,0.88,1.0),0.062)]):
            ang=phase+k*math.pi
            anchor=np.array([0.0,1.02,0.0])
            center=anchor+right*(0.92*math.cos(ang))+up*(0.16+0.52*math.sin(ang))-fwd*0.18
            splat_orb(glow,base,center,rad,color,1.35*sm_vis,eye,right,up,fwd)
            trail_ang=ang-np.linspace(0.04,0.62,34)
            trail=(anchor[None,:]+right[None,:]*(0.92*np.cos(trail_ang))[:,None]
                   +up[None,:]*(0.16+0.52*np.sin(trail_ang))[:,None]-fwd[None,:]*0.18)
            sx,sy,z,ok=project(trail,eye,right,up,fwd)
            fade=np.linspace(0.30,0.02,len(trail))[:,None]
            c=np.array(color,np.float32)[None,:]*(sm_vis*fade)
            splat(glow,sx[ok],sy[ok],c[ok],SPLAT2)

    # body point cloud
    if body_alpha > 0.003:
        sx, sy, z, ok = project(BODY_P, eye, right, up, fwd)
        n = BODY_N
        nvx = n @ right; nvy = n @ up; nvz = -(n @ fwd)
        lx = -0.38+0.55*math.sin((t-30.0)*0.42)*yy_vis
        diffuse = np.clip(nvx*lx + nvy*0.52 + nvz*0.76, 0, 1)
        fres = np.clip(1-np.abs(nvz),0,1)**2.4
        bright = body_alpha*(0.085 + 0.32*diffuse + 0.95*fres) * BODY_NOISE
        bright *= np.clip(3.6/np.maximum(z,0.5), 0.55, 1.5)**0.8
        # materialize sweep: points appear bottom->top with shimmer edge
        sweep = smooth(1.8, 7.2, t)*2.1 - 0.15
        appear = np.clip((sweep - BODY_P[:,1])*6, 0, 1)
        bright *= appear * BODY_MASK
        col = np.stack([bright*0.20, bright*0.44, bright*1.02], axis=1).astype(np.float32)
        m = ok & (bright > 0.004)
        splat(base, sx[m], sy[m], col[m]*0.175, SPLAT3)

    # meridians
    act_name, act_shichen = active_meridian(t)
    for name, m in MER.items():
        inten = meridian_intensity(name, t) * body_alpha
        if inten <= 0.01: continue
        for pts, nrms in m['lines']:
            sx, sy, z, ok = project(pts, eye, right, up, fwd)
            facing = np.clip(-(nrms @ fwd), -1, 1)
            vis = 0.22 + 0.78*np.clip(facing*1.6+0.25, 0, 1)   # far side dimmer
            ph = (np.arange(len(pts))/max(len(pts),1) - (t*0.42 % 1.0))
            pulse = 1.0 + 1.05*np.exp(-(ph*7)**2) + 1.05*np.exp(-((ph+1)*7)**2)
            c = (m['color'][None,:] * (inten*vis*pulse)[:,None]).astype(np.float32)
            splat(glow, sx[ok], sy[ok], c[ok]*0.30, SPLAT3)
            splat(base, sx[ok], sy[ok], c[ok]*0.55, SPLAT2)
    # twinkle acupoint nodes (finale + gentle always after 45)
    node_vis = smooth(6, 10, t)*0.35 + smooth(30, 40, t)*0.35 + smooth(74, 80, t)*0.9
    if node_vis > 0.02:
        sx, sy, z, ok = project(NODE_P, eye, right, up, fwd)
        tw = 0.5+0.5*np.sin(t*2.6 + NODE_PHASE)
        c = np.tile(np.array([1.0,0.88,0.60],np.float32),(len(sx),1))*(node_vis*tw*0.20)[:,None]
        splat(glow, sx[ok], sy[ok], c[ok], SPLAT2)

    # bloom: blur glow layer and add
    glow_u8 = Image.fromarray(np.clip(glow*255,0,255).astype(np.uint8))
    bloom = glow_u8.resize((SW//2, SH//2), Image.BILINEAR).filter(ImageFilter.GaussianBlur(5))
    bloom = bloom.resize((SW,SH), Image.BILINEAR)
    base = base + glow*0.85 + np.asarray(bloom, np.float32)/255.0*0.85

    # tonemap + upscale
    img = 1.0 - np.exp(-base*1.55)
    img = np.clip(img, 0, 1)**0.92
    frame = Image.fromarray((img*255).astype(np.uint8)).resize((W,H), Image.LANCZOS)
    # vignette
    frame = Image.blend(frame, frame.filter(ImageFilter.GaussianBlur(2)), 0.18)
    d = ImageDraw.Draw(frame, 'RGBA')
    draw_overlays(d, t, eye, right, up, fwd, mansion_screen, act_name, act_shichen)
    return frame

def draw_overlays(d, t, eye, right, up, fwd, mansion_screen, act_name, act_shichen):
    # Episode badge
    ba = int(235*smooth(0.8, 2.2, t))
    if ba > 0:
        d.line([(64,86),(150,86)], fill=GOLD+(ba,), width=2)
        draw_text(d, (64,116), '倪海厦黄帝内经 · 第一集', 34, GOLD,
                  anchor='lm', alpha=ba, spacing=3)
        draw_text(d, (64,158), '上 古 天 真', 26, (200,212,235),
                  anchor='lm', alpha=int(ba*0.85), spacing=8)
    # Mansion labels; quieter near body except active season.
    label_phase = 0.30+0.70*smooth(9.0,12.0,t)
    if 12.0 <= t < 52.0: label_phase *= 0.62
    for mi,(sx, sy, z, ok, qi, j, inten) in enumerate(mansion_screen):
        if not ok: continue
        mpos=MANSIONS[mi][0]-np.array([0.0,1.02,0.0])
        edir=eye-np.array([0.0,1.02,0.0])
        near=float(np.dot(mpos/np.linalg.norm(mpos),edir/np.linalg.norm(edir)))
        near_a=float(np.clip((near+0.05)/0.80,0.03,1.0))
        ch = QUADRANTS[qi]['mansions'][j]
        depth_a = np.clip(1.9/z, 0.12, 1.0)
        edge = np.clip(min(sx*2, W-sx*2)/90.0, 0, 1)
        depth_a *= edge
        qa, qb = QUAD_T[qi]
        if not (qa <= t < qb) and abs(sx*2-W/2) < 240 and 480 < sy*2 < 1420:
            depth_a *= 0.28
        alpha = int(235*np.clip(inten,0,1)*depth_a*near_a*label_phase)
        if alpha < 14: continue
        col = tuple(int(c*255) for c in QUADRANTS[qi]['color'])
        draw_text(d, (sx*2, sy*2-34), ch, 30, col, alpha=alpha)
    # Dialogue orb labels.
    dia_vis = smooth(11.5,14.0,t)*(1.0-smooth(28.5,30.5,t))
    if dia_vis > 0.02:
        bob = 0.035*math.sin(t*1.35)
        anchor=np.array([0.0,1.02,0.0])
        labels = [(anchor-right*0.62+up*(0.40+bob)-fwd*0.05,'黄帝',(255,224,160)),
                  (anchor+right*0.62+up*(0.40-bob)-fwd*0.05,'岐伯',(190,220,255))]
        for pos,nm,col in labels:
            sx,sy,z,ok = project(pos[None,:],eye,right,up,fwd)
            if ok[0]:
                draw_text(d,(sx[0]*2,sy[0]*2-118),nm,44,col,bold=True,
                          alpha=int(245*dia_vis),spacing=10)
    # Chapter cards.
    cards = [
        (12.0,30.0,'黄帝问岐伯','上古之人 · 春秋皆度百岁',(245,226,180)),
        (30.0,52.0,'法于阴阳','和于术数 · 形与神俱',(255,220,150)),
    ]
    for a,b,title,sub,col in cards:
        vis=smooth(a+0.5,a+1.8,t)*(1.0-smooth(b-1.0,b+0.4,t))
        if vis>0.02:
            alpha=int(255*vis)
            draw_text(d,(W/2,268),title,72,col,bold=True,alpha=alpha,spacing=14)
            draw_text(d,(W/2,338),sub,32,(225,232,245),alpha=int(alpha*0.92),spacing=5)
            d.line([(W/2-120,382),(W/2+120,382)],fill=col+(int(alpha*0.7),),width=2)
    # Season cards.
    for qi,q in enumerate(QUADRANTS):
        a,b=QUAD_T[qi]
        vis=smooth(a+0.3,a+1.4,t)*(1.0-smooth(b-0.5,b+0.5,t))
        if vis<=0.02: continue
        alpha=int(255*vis)
        col=tuple(int(c*255) for c in q['color'])
        draw_text(d,(W/2,268),SEASONS[qi]['name'],82,col,bold=True,alpha=alpha,spacing=22)
        draw_text(d,(W/2,342),SEASONS[qi]['sub'],32,(228,234,246),
                  alpha=int(alpha*0.94),spacing=4)
        d.line([(W/2-120,386),(W/2+120,386)],fill=col+(int(alpha*0.75),),width=2)
    # Opening titles.
    ta=smooth(1.8,3.6,t)*(1.0-smooth(9.8,11.4,t))
    if ta>0.02:
        alpha=int(255*ta)
        draw_text(d,(W/2,408),'倪海厦黄帝内经',88,(246,239,224),bold=True,
                  alpha=alpha,spacing=13)
        d.line([(W/2-190,492),(W/2+190,492)],fill=GOLD+(int(alpha*0.9),),width=2)
        draw_text(d,(W/2,556),'第一集 · 上古天真',48,GOLD,alpha=alpha,spacing=11)
    # Finale title.
    fa=smooth(79.0,82.0,t)*(1.0-smooth(87.8,89.6,t))
    if fa>0.02:
        alpha=int(255*fa)
        draw_text(d,(W/2,392),'上古天真',104,(246,239,224),bold=True,
                  alpha=alpha,spacing=30)
        d.line([(W/2-150,478),(W/2+150,478)],fill=GOLD+(int(alpha*0.85),),width=2)
    # Subtitle. Long dialogue lines get a slightly smaller size.
    s,alpha_f=subtitle_at(t)
    if s and alpha_f>0.02:
        alpha=int(255*alpha_f)
        size=42 if len(s)>17 else 47
        draw_text(d,(W/2,H-215),s,size,(241,243,249),alpha=alpha,spacing=4)
        d.line([(W/2-46,H-262),(W/2+46,H-262)],fill=GOLD+(int(alpha*0.85),),width=2)
    # Footer from yin-yang chapter onward.
    fo=smooth(30.0,33.0,t)
    if fo>0.02:
        draw_text(d,(W/2,H-72),
                  '穴位数据 Acu361 (CC BY-SA 4.0) · 传统文化科普，不构成医疗建议',
                  23,(160,172,196),alpha=int(205*fo),spacing=3)

# ---------------------------------------------------------------- audio
def make_audio(path):
    sr = 44100; n = int(DUR*sr)
    t = np.arange(n)/sr
    audio = np.zeros((n,2), np.float32)
    # pentatonic pad chords shifting per section: C G A F-ish roots
    sections = [(0,12,130.81),(12,30,146.83),(30,52,164.81),(52,63,196.0),
                (63,74,220.0),(74,90,130.81)]
    for a,b,root in sections:
        i0,i1 = int(a*sr), int(b*sr)
        tt = t[i0:i1]-a
        env = np.minimum(1, tt/2.5)*np.minimum(1,(b-a-tt)/2.5)
        for mult, amp in [(1,0.16),(1.5,0.07),(2,0.09),(2.5,0.035),(3,0.03)]:
            f = root*mult
            ph = 2*math.pi*f*tt
            audio[i0:i1,0] += amp*env*np.sin(ph)
            audio[i0:i1,1] += amp*env*np.sin(ph*1.0015+0.4)
    # low pulse heartbeat-ish in opening
    for start in list(np.arange(0.5,12,1.45))+[30.0,52.0,57.5,63.0,68.5,74.0,82.0]:
        i0 = int(start*sr); L = int(0.5*sr)
        tt = np.arange(L)/sr
        env = np.exp(-tt*7)
        audio[i0:i0+L] += (0.20*env*np.sin(2*math.pi*55*tt))[:,None]
    # plucks: quadrant starts, meridian ignitions, finale
    scale = [261.63,293.66,329.63,392.0,440.0,523.25,587.33,659.25,784.0,880.0]
    events = [(5.8,4),(12.0,2),(18.0,3),(24.0,5),(30.0,7),(37.0,4),(44.5,6),
              (52.0,2),(57.5,7),(63.0,5),(68.5,1),(74.0,9),(80.0,7),(85.5,4)]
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
    # master fade + soft clip
    fade = np.minimum(1, t/1.2)*np.minimum(1,(DUR-t)/2.5)
    audio *= fade[:,None]
    audio = np.tanh(audio*1.15)*0.82
    pcm = (audio*32767).astype(np.int16)
    import wave
    with wave.open(path,'wb') as wf:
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
    print('segment done', out, flush=True)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'test'
    here = os.path.dirname(os.path.abspath(__file__))
    if mode == 'test':
        times = [float(x) for x in sys.argv[2:]] or [5,14,25,38,50,60,75,86]
        print('body points', len(BODY_P))
        for tt in times:
            img = render_frame(tt)
            p = os.path.join(here, f'neijingep01test-{tt:05.1f}.png')
            img.save(p); print(p)
    elif mode == 'segment':
        render_segment(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    elif mode == 'full':
        seg_dir = os.path.join(here, 'segments_neijing_ep01'); os.makedirs(seg_dir, exist_ok=True)
        bounds = [(0,22.5),(22.5,45),(45,67.5),(67.5,90)]
        procs = []
        for i,(a,b) in enumerate(bounds):
            out = os.path.join(seg_dir, f'seg{i}.mp4')
            procs.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), 'segment',
                 str(a), str(b), out]))
        audio_path = os.path.join(here, 'audio_neijing_ep01.wav')
        make_audio(audio_path)
        for p in procs: p.wait()
        lst = os.path.join(seg_dir, 'list.txt')
        with open(lst,'w') as f:
            for i in range(4): f.write(f"file 'seg{i}.mp4'\n")
        final = os.path.expanduser('~/workspace/your_files/neijing-ep01.mp4')
        subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',lst,
                        '-i',audio_path,'-c:v','copy','-c:a','aac','-b:a','160k',
                        '-shortest', final], check=True)
        print('FINAL', final)
