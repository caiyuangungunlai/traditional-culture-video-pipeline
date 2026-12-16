#!/usr/bin/env python3
"""人纪·针灸大成第二集 — 任督二脉要穴。Real Z-Anatomy skin mesh (GLB),
670 acupoints + 14 meridian surface polylines from Acu361 v1.0.1
(CC BY-SA 4.0, user-approved download, data files only).
Holographic 3D body, 28-mansion ring, cinematic orbit. 1080x1920 30fps ~90s."""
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

ACUPOINT_NAMES = ['关元','气海','神阙','中脘','膻中','天突','承浆',
                  '长强','腰阳关','命门','至阳','大椎','风府','百会','水沟']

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
    keys = [  # t, az, el, radius, ty
        (0,-46,15,6.0,1.05),(10,-6,9,4.2,1.02),(16,4,8,3.55,1.05),
        (19,166,9,3.45,1.0),(25,178,10,3.35,1.05),
        (28.5,354,9,3.35,1.05),(33,2,9,3.3,1.08),
        (35.5,64,10,3.4,1.05),(40,72,10,3.35,1.08),
        (42.5,14,9,3.35,1.0),(47,22,9,3.3,1.05),
        (49.5,-28,10,3.35,1.0),(54,-20,10,3.3,1.05),
        (56.5,26,10,3.35,1.02),(61,34,10,3.4,1.05),
        (66,4,9,3.7,1.02),(70,-4,9,3.9,1.02),
        (82,10,10,3.9,1.02),(90,54,13,4.7,1.02)]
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

REN_POINTS = [('关元','元气之关 · 脐下三寸'),('气海','生气之海'),
              ('神阙','脐中 · 先天之根'),('中脘','胃之募穴'),
              ('膻中','气会膻中'),('天突','喉下凹陷'),('承浆','任脉终点')]
DU_POINTS = [('长强','督脉起点'),('腰阳关','腰部阳关'),('命门','生命之门 · 对脐'),
             ('至阳','背部阳气最盛'),('大椎','诸阳之会'),('风府','风之门户'),
             ('百会','头顶 · 诸阳汇聚'),('水沟','人中 · 督脉绕至面部')]
REN_T0, REN_DT = 12.5, 4.2
DU_T0, DU_DT = 47.0, 3.0
RENZHONG_T = 71.5
ZHOUTIAN_T = (999.0, 1000.0)

def point_schedule():
    ev = []
    for i,(nm,mean) in enumerate(REN_POINTS):
        ev.append((REN_T0+i*REN_DT, REN_DT, nm, mean, '任脉'))
    for i,(nm,mean) in enumerate(DU_POINTS[:-1]):
        ev.append((DU_T0+i*DU_DT, DU_DT+0.5, nm, mean, '督脉'))
    ev.append((RENZHONG_T, 3.0, DU_POINTS[-1][0], DU_POINTS[-1][1], '督脉'))
    return ev
POINT_EVENTS = []


# 六经章节: (t0,t1,经名,门序,比喻句,颜色)
GATES = [
 (20,27,'足太阳膀胱经','第一道门 · 太阳','病邪先敲最外层的大门',(140,190,255)),
 (27,34,'足阳明胃经','第二道门 · 阳明','再往里，是阳气最盛的一层',(255,214,140)),
 (34,41,'足少阳胆经','第三道门 · 少阳','半表半里，像门轴一样枢转',(130,235,170)),
 (41,48,'足太阴脾经','第四道门 · 太阴','越过三阳，进入三阴的里层',(255,190,120)),
 (48,55,'足少阴肾经','第五道门 · 少阴','深到心肾，是身体的根本',(150,170,255)),
 (55,62,'足厥阴肝经','第六道门 · 厥阴','最后一层，阴阳在此交接',(110,230,150)),
]
GATE_NAMES=[g[2] for g in GATES]
def gate_at(t):
    for g in GATES:
        if g[0]<=t<g[1]: return g
    return None

def meridian_intensity(name, t):
    if name in GATE_NAMES:
        g = gate_at(t)
        if g and name==g[2]:
            return 0.25+1.15*smooth(g[0],g[0]+1.6,t)
        # already-lit gates stay glowing dimmer; recap/finale all lit
        lit = any(name==gg[2] and t>=gg[1] for gg in GATES)
        base = 0.34 if lit else 0.10*smooth(4,9,t)
        if t>=62: base = 0.85+0.15*math.sin(t*1.4+GATE_NAMES.index(name))
        return base
    return 0.10*smooth(82,86,t)

def active_meridian(t):
    g=gate_at(t)
    return (g[2],None) if g else (None,None)

SUBTITLES = [
 (1.5,5.5,'两千年前，一本书定下中医的规矩'),
 (5.5,9.8,'今天开始，我们一集一集读懂它'),
 (10.2,15.0,'东汉末年，张仲景写下《伤寒杂病论》'),
 (15.0,19.8,'后人尊他为医圣，经方由此而生'),
 (20.2,23.6,'倪师讲伤寒论，先抓一个总纲：六经'),
 (23.6,27.0,'把身体想成六道城门'),
 (27.2,30.6,'太阳在最外层，像城墙和大门'),
 (30.6,34.0,'阳明阳气最盛，像城里的闹市'),
 (34.2,37.6,'少阳半表半里，像转动的门轴'),
 (37.6,41.0,'三阳讲完，病邪再深就进三阴'),
 (41.2,44.6,'太阴是里层的第一道门'),
 (44.6,48.0,'脾胃为后天之本'),
 (48.2,51.6,'少阴深到心肾，是先天根本'),
 (51.6,55.0,'这一层，最怕阳气衰微'),
 (55.2,58.6,'厥阴是最后一层'),
 (58.6,62.0,'阴阳交接，寒热错杂'),
 (62.2,66.0,'倪师的思路：先辨六经，再谈方药'),
 (66.0,69.8,'病在哪一层，方就对哪一层'),
 (70.2,74.0,'比如太阳病的代表方：桂枝汤'),
 (74.0,78.0,'桂枝、芍药、甘草、生姜、大枣'),
 (78.0,81.8,'五味药，配伍成经方的样子'),
 (82.2,85.6,'记住顺序：太阳、阳明、少阳'),
 (85.6,88.2,'太阴、少阴、厥阴，由表入里'),
 (88.2,90.0,'下一集 · 太阳病与桂枝汤'),
]

def subtitle_at(t):
    for a, b, s in SUBTITLES:
        if a <= t < b:
            alpha = smooth(a, a+0.6, t) * (1 - smooth(b-0.5, b, t))
            return s, alpha
    return None, 0


# ---- procedural 3D herb point clouds (stylized, not scanned models) ----
def _herb_clouds():
    r=np.random.default_rng(99); out={}
    # 桂枝: branching twig
    pts=[]; cols=[]
    def branch(p,d,length,rad,depth):
        n=max(8,int(length*260))
        for i in range(n):
            q=p+d*(length*i/n)+r.normal(0,rad,3)
            pts.append(q); cols.append((0.62,0.38,0.20))
        if depth>0:
            for sgn in (1,-1):
                nd=d+np.array([sgn*0.55,r.uniform(0.1,0.4),r.uniform(-0.2,0.2)])
                nd/=np.linalg.norm(nd)
                branch(p+d*length*0.75,nd,length*0.62,rad*0.8,depth-1)
    branch(np.array([0.,-0.16,0.]),np.array([0.08,1.,0.])/1.003,0.30,0.006,2)
    out['桂枝']=(np.array(pts,np.float32),np.array(cols,np.float32))
    # 芍药: layered petals
    pts=[];cols=[]
    for layer,(rad,yy,nn) in enumerate([(0.085,-0.03,900),(0.062,0.005,800),(0.038,0.04,650)]):
        a=r.uniform(0,2*math.pi,nn); rr=rad*np.sqrt(r.uniform(0.25,1,nn))
        pts.append(np.stack([rr*np.cos(a),yy+0.035*(rr/rad)**2+r.normal(0,0.006,nn),rr*np.sin(a)],axis=1))
        base=np.array([0.98,0.62,0.72])*(0.8+0.2*layer)
        cols.append(np.tile(base,(nn,1))*r.uniform(0.8,1.05,(nn,1)))
    a=r.uniform(0,2*math.pi,260); rr=0.02*np.sqrt(r.uniform(0,1,260))
    pts.append(np.stack([rr*np.cos(a),0.055+r.normal(0,0.008,260),rr*np.sin(a)],axis=1))
    cols.append(np.tile(np.array([1.0,0.82,0.35]),(260,1)))
    out['芍药']=(np.concatenate(pts).astype(np.float32),np.concatenate(cols).astype(np.float32))
    # 甘草: long root
    n=1500; yy=np.linspace(-0.17,0.17,n); a=r.uniform(0,2*math.pi,n)
    rad=0.020*(1-0.45*np.abs(yy)/0.17)
    pts=np.stack([rad*np.cos(a)+0.03*np.sin(yy*9),yy,rad*np.sin(a)],axis=1)
    out['甘草']=(pts.astype(np.float32),np.tile(np.array([0.78,0.58,0.34]),(n,1)).astype(np.float32)*r.uniform(0.75,1.05,(n,1)).astype(np.float32))
    # 生姜: knobbly rhizome blobs
    pts=[];cols=[]
    for c,rad in [((0,0,0),0.062),((0.075,0.03,0.01),0.045),((-0.07,0.035,-0.01),0.048),((0.02,0.075,0.02),0.038),((-0.03,-0.06,0.02),0.042)]:
        nn=650; d=r.normal(size=(nn,3)); d/=np.linalg.norm(d,axis=1,keepdims=True)
        pts.append(np.array(c)+d*rad*r.uniform(0.82,1.0,(nn,1)))
        cols.append(np.tile(np.array([0.92,0.78,0.52]),(nn,1))*r.uniform(0.8,1.05,(nn,1)))
    out['生姜']=(np.concatenate(pts).astype(np.float32),np.concatenate(cols).astype(np.float32))
    # 大枣: red ellipsoids cluster
    pts=[];cols=[]
    for c in [(0,0.05,0),(0.07,-0.03,0.02),(-0.07,-0.035,-0.01)]:
        nn=800; d=r.normal(size=(nn,3)); d/=np.linalg.norm(d,axis=1,keepdims=True)
        pts.append(np.array(c)+d*np.array([0.042,0.058,0.042])*r.uniform(0.9,1.0,(nn,1)))
        cols.append(np.tile(np.array([0.82,0.20,0.16]),(nn,1))*r.uniform(0.75,1.1,(nn,1)))
    out['大枣']=(np.concatenate(pts).astype(np.float32),np.concatenate(cols).astype(np.float32))
    return out
HERBS=_herb_clouds()
HERB_ORDER=['桂枝','芍药','甘草','生姜','大枣']
def herb_pose(i,t):
    # arc in front of body, gentle bob + spin handled per-point
    x=(i-2)*0.245; z=0.62-0.04*abs(i-2)
    y=0.72+(0.13 if i%2 else 0.0)+0.02*math.sin(t*1.3+i*1.7)
    return np.array([x,y,z])

# ---------------------------------------------------------------- frame
def render_frame(t):
    eye, right, up, fwd, target = camera(t)
    az = math.degrees(math.atan2(eye[0], eye[2]))
    base = np.roll(NEBULA, int(az*0.55), axis=1)[:, :SW].copy()
    glow = np.zeros((SH,SW,3), np.float32)

    # stars
    sx, sy, z, ok = project(STARS_P, eye, right, up, fwd)
    tw = 0.75 + 0.25*np.sin(t*1.7 + np.arange(len(sx))*1.37)
    splat(base, sx[ok], sy[ok], STARS_C[ok]*(tw[ok,None]*0.85), SPLAT2)

    # ground disc
    disc_a = np.linspace(0, 2*math.pi, 140)
    for rr, inten in [(0.58,0.30),(0.44,0.16)]:
        ring_pts = np.stack([rr*np.cos(disc_a), np.full(140,0.015),
                             rr*np.sin(disc_a)], axis=1)
        sx, sy, z, ok = project(ring_pts, eye, right, up, fwd)
        splat(glow, sx[ok], sy[ok],
              np.tile(np.array([0.25,0.45,0.85],np.float32)*inten,(ok.sum(),1)), SPLAT2)

    body_alpha = smooth(3.2, 8.0, t)
    # mansion ring
    ring_ignite = smooth(1.2, 7.5, t)
    mansion_screen = []
    ring_boost = 0.35 + 0.65*smooth(ZHOUTIAN_T[0], ZHOUTIAN_T[0]+3, t)
    for (pos, qi, j) in MANSIONS:
        inten = ring_ignite*ring_boost*(0.8 + 0.2*math.sin(t*1.3 + j))
        sx, sy, z, ok = project(pos[None,:], eye, right, up, fwd)
        mansion_screen.append((sx[0], sy[0], z[0], ok[0], qi, j, inten))
        if ok[0]:
            col = np.array(QUADRANTS[qi]['color'], np.float32)[None,:] * (0.9*inten)
            splat(glow, sx, sy, col, SPLAT3)
            splat(base, sx, sy, col*1.2 + 0.22*inten, SPLAT2)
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
    splat(glow, sx[ok], sy[ok], acol[ok]*(0.13*ring_ignite*ring_boost), SPLAT2)

    # body point cloud
    if body_alpha > 0.003:
        sx, sy, z, ok = project(BODY_P, eye, right, up, fwd)
        n = BODY_N
        nvx = n @ right; nvy = n @ up; nvz = -(n @ fwd)
        diffuse = np.clip(nvx*(-0.38) + nvy*0.52 + nvz*0.76, 0, 1)
        fres = np.clip(1-np.abs(nvz),0,1)**2.4
        bright = body_alpha*(0.085 + 0.32*diffuse + 0.95*fres) * BODY_NOISE
        bright *= np.clip(3.6/np.maximum(z,0.5), 0.55, 1.5)**0.8
        # materialize sweep: points appear bottom->top with shimmer edge
        sweep = smooth(3.2, 8.0, t)*2.1 - 0.15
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
            if t >= ZHOUTIAN_T[0]: vis = np.maximum(vis, 0.62)
            pulse = np.ones(len(pts), np.float32)
            if name == act_name:
                ph = (np.arange(len(pts))/max(len(pts),1) - (t*0.55 % 1.0))
                pulse = 1.0 + 1.6*np.exp(-(ph*7)**2) + 1.6*np.exp(-((ph+1)*7)**2)
            c = (m['color'][None,:] * (inten*vis*pulse)[:,None]).astype(np.float32)
            splat(glow, sx[ok], sy[ok], c[ok]*0.30, SPLAT3)
            splat(base, sx[ok], sy[ok], c[ok]*0.55, SPLAT2)
    # twinkle acupoint nodes (finale + gentle always after 45)
    node_vis = smooth(84, 87, t)*0.55
    if node_vis > 0.02:
        sx, sy, z, ok = project(NODE_P, eye, right, up, fwd)
        tw = 0.5+0.5*np.sin(t*2.6 + NODE_PHASE)
        c = np.tile(np.array([1.0,0.88,0.60],np.float32),(len(sx),1))*(node_vis*tw*0.20)[:,None]
        splat(glow, sx[ok], sy[ok], c[ok], SPLAT2)

    # tour point flares (real coordinates)
    for (t0, dt, nm, mean, mer) in POINT_EVENTS:
        if t < t0: continue
        pos, nrm = ACU_P[nm]
        age = t - t0
        flare = math.exp(-age*1.1)*1.6 + 0.55
        if t > t0+dt: flare = 0.40
        sx, sy, z, ok = project(pos[None,:], eye, right, up, fwd)
        if ok[0]:
            c = np.array([1.0,0.86,0.52],np.float32)[None,:]*flare
            splat(glow, sx, sy, c*0.9, SPLAT3)
            splat(base, sx, sy, c, SPLAT2)
    # small-zhoutian orb: down 任脉 (top->bottom), up 督脉 (bottom->top)
    if ZHOUTIAN_T[0] <= t < ZHOUTIAN_T[1]+1.5:
        ren_line = MER['任脉']['lines'][0][0]      # bottom -> top
        du_line = MER['督脉']['lines'][0][0]       # bottom -> top(face)
        cyc = ((t-ZHOUTIAN_T[0]) % 5.2) / 5.2
        if cyc < 0.5:
            line, s = ren_line[::-1], cyc*2
        else:
            line, s = du_line, (cyc-0.5)*2
        vis = smooth(ZHOUTIAN_T[0], ZHOUTIAN_T[0]+1.2, t)*(1-smooth(ZHOUTIAN_T[1], ZHOUTIAN_T[1]+1.2, t))
        for k in range(14):
            sk = s - k*0.012
            if sk < 0: continue
            idx = min(len(line)-1, int(sk*len(line)))
            p = line[idx][None,:]
            sx, sy, z, ok = project(p, eye, right, up, fwd)
            if ok[0]:
                inten = vis*(2.6 if k==0 else 1.2*(1-k/14))
                c = np.array([1.0,0.88,0.55],np.float32)[None,:]*inten
                splat(glow, sx, sy, c, SPLAT3)
                splat(base, sx, sy, c*1.3, SPLAT2)
                if k == 0:
                    for dx,dy in [(2,0),(-2,0),(0,2),(0,-2),(1,1),(-1,-1),(1,-1),(-1,1)]:
                        splat(glow, sx+dx, sy+dy, c*0.45, SPLAT3)


    # herbs (70-82s): procedural 3D point clouds orbiting in front
    herb_a=smooth(69.5,71.5,t)*(1-smooth(81.0,82.5,t))
    if herb_a>0.02:
        for i,nm in enumerate(HERB_ORDER):
            pts,cols=HERBS[nm]
            spin=t*0.55+i*1.26
            cs,sn=math.cos(spin),math.sin(spin)
            rot=np.stack([pts[:,0]*cs+pts[:,2]*sn,pts[:,1],-pts[:,0]*sn+pts[:,2]*cs],axis=1)*1.15
            world=rot+herb_pose(i,t)
            sx,sy,z,ok=project(world.astype(np.float32),eye,right,up,fwd)
            c=cols*(herb_a*0.55)
            splat(glow,sx[ok],sy[ok],c[ok]*0.8,SPLAT3)
            splat(base,sx[ok],sy[ok],c[ok],SPLAT2)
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
    # episode badge
    ba = int(235*smooth(0.8, 2.2, t))
    if ba > 0:
        d.line([(64,86),(150,86)], fill=GOLD+(ba,), width=2)
        draw_text(d, (64,116), '倪海厦伤寒论 · 第一集', 34, GOLD, anchor='lm', alpha=ba, spacing=3)
        draw_text(d, (64,158), '六 经 是 什 么', 26, (200,212,235), anchor='lm', alpha=int(ba*0.8), spacing=6)
    # mansion labels (faint)
    for (sx, sy, z, ok, qi, j, inten) in mansion_screen:
        if not ok: continue
        ch = QUADRANTS[qi]['mansions'][j]
        depth_a = np.clip(1.9/z, 0.10, 1.0)
        edge = np.clip(min(sx*2, W-sx*2)/90.0, 0, 1)
        depth_a *= edge
        if abs(sx*2-W/2) < 240 and 480 < sy*2 < 1420:
            depth_a *= 0.35
        alpha = int(200*np.clip(inten,0,1)*depth_a)
        if t >= 10: alpha = int(alpha*0.28)
        if alpha < 14: continue
        col = tuple(int(c*255) for c in QUADRANTS[qi]['color'])
        draw_text(d, (sx*2, sy*2-34), ch, 30, col, alpha=alpha)
    # gate chapter card
    g=gate_at(t)
    if g:
        fade=smooth(g[0],g[0]+0.8,t)*(1-smooth(g[1]-0.6,g[1],t))
        alpha=int(245*fade)
        draw_text(d,(W/2,262),g[3],62,g[5],bold=True,alpha=alpha,spacing=8)
        draw_text(d,(W/2,338),g[2],38,(235,238,248),alpha=int(alpha*0.92),spacing=6)
        draw_text(d,(W/2,392),g[4],34,GOLD,alpha=int(alpha*0.95),spacing=4)
        # six gate dots progress
        idx=GATES.index(g)
        for i in range(6):
            x=W/2+(i-2.5)*54; y=452
            col=GATES[i][5] if i<=idx else (90,100,125)
            r=11 if i==idx else 8
            d.ellipse([x-r,y-r,x+r,y+r],fill=col+(alpha,))
    # 张仲景 card 10-20
    za=smooth(10.4,11.6,t)*(1-smooth(18.8,19.8,t))
    if za>0.02:
        alpha=int(250*za)
        draw_text(d,(W/2,268),'张仲景',84,(245,238,222),bold=True,alpha=alpha,spacing=22)
        d.line([(W/2-150,338),(W/2+150,338)],fill=GOLD+(int(alpha*0.85),),width=2)
        draw_text(d,(W/2,392),'东汉 · 医圣 · 经方之祖',42,GOLD,alpha=alpha,spacing=8)
    # 倪师思路 card 62-70
    na=smooth(62.4,63.6,t)*(1-smooth(68.8,69.8,t))
    if na>0.02:
        alpha=int(250*na)
        draw_text(d,(W/2,272),'先辨六经',76,(245,238,222),bold=True,alpha=alpha,spacing=18)
        draw_text(d,(W/2,372),'再 谈 方 药',46,GOLD,alpha=alpha,spacing=14)
    # herb labels 70-82
    herb_a=smooth(69.5,71.5,t)*(1-smooth(81.0,82.5,t))
    if herb_a>0.05:
        draw_text(d,(W/2,262),'桂枝汤 · 五味',58,(255,226,170),bold=True,alpha=int(245*herb_a),spacing=10)
        for i,nm in enumerate(HERB_ORDER):
            pos=herb_pose(i,t)+np.array([0,-0.24,0])
            sx,sy,z,ok=project(pos[None,:].astype(np.float32),eye,right,up,fwd)
            if ok[0]:
                draw_text(d,(sx[0]*2,sy[0]*2),nm,40,(245,240,226),bold=True,alpha=int(250*herb_a),spacing=4)
    # recap 82-88
    ra=smooth(82.4,83.6,t)*(1-smooth(87.6,88.4,t))
    if ra>0.02:
        alpha=int(250*ra)
        draw_text(d,(W/2,262),'六经顺序',64,(245,238,222),bold=True,alpha=alpha,spacing=16)
        draw_text(d,(W/2,350),'太阳 → 阳明 → 少阳',44,GOLD,alpha=alpha,spacing=4)
        draw_text(d,(W/2,418),'太阴 → 少阴 → 厥阴',44,GOLD,alpha=alpha,spacing=4)
    # point labels: current big card, past points small
    for idx, (t0, dt, nm, mean, mer) in enumerate(POINT_EVENTS):
        if t < t0: continue
        pos, nrm = ACU_P[nm]
        sx, sy, z, ok = project(pos[None,:], eye, right, up, fwd)
        if not ok[0]: continue
        facing = float(-(nrm @ fwd))
        if facing < 0.12: continue
        x, y = sx[0]*2, sy[0]*2
        current = t < t0+dt
        side = 1 if idx % 2 == 0 else -1
        if current:
            fade = smooth(t0, t0+0.7, t)*(1-smooth(t0+dt-0.5, t0+dt, t))
            alpha = int(255*fade)
            if alpha < 10: continue
            lx = x + side*230; ly = y - 40
            d.line([(x,y),(x+side*80,ly),(lx,ly)], fill=GOLD+(int(alpha*0.9),), width=2)
            d.ellipse([x-7,y-7,x+7,y+7], fill=(255,228,165,alpha))
            draw_text(d, (lx+side*18, ly-26), nm, 54, (255,234,190), bold=True,
                      anchor='lm' if side>0 else 'rm', alpha=alpha)
            draw_text(d, (lx+side*18, ly+30), mean, 30, (222,230,244),
                      anchor='lm' if side>0 else 'rm', alpha=int(alpha*0.95))
        else:
            alpha = int(150*(1-smooth(74.5, 76.5, t)))
            d.ellipse([x-4,y-4,x+4,y+4], fill=(255,225,160,alpha))
            draw_text(d, (x+side*26, y), nm, 27, (235,224,198),
                      anchor='lm' if side>0 else 'rm', alpha=alpha)
    # small-zhoutian orb (overlay, large soft glow + trail)
    if ZHOUTIAN_T[0] <= t < ZHOUTIAN_T[1]+1.5:
        ren_line = MER['任脉']['lines'][0][0]; du_line = MER['督脉']['lines'][0][0]
        vis = smooth(ZHOUTIAN_T[0], ZHOUTIAN_T[0]+1.2, t)*(1-smooth(ZHOUTIAN_T[1], ZHOUTIAN_T[1]+1.2, t))
        for k in range(16):
            tt = t - k*0.09
            cyc = ((tt-ZHOUTIAN_T[0]) % 5.2) / 5.2
            line, s = (ren_line[::-1], cyc*2) if cyc < 0.5 else (du_line, (cyc-0.5)*2)
            idx = min(len(line)-1, int(s*len(line)))
            sx, sy, z, ok = project(line[idx][None,:], eye, right, up, fwd)
            if not ok[0]: continue
            x, y = sx[0]*2, sy[0]*2
            r = (30 if k == 0 else max(4, 20-k*1.1))
            a = int(vis*(210 if k == 0 else 120*(1-k/16)))
            for rr, aa in [(r, a//4), (r*0.62, a//2), (r*0.34, a)]:
                d.ellipse([x-rr,y-rr,x+rr,y+rr], fill=(255,222,150,aa))
    # opening titles
    ta = smooth(1.6, 3.2, t)*(1-smooth(8.2, 9.6, t))
    if ta > 0.02:
        alpha = int(255*ta)
        draw_text(d, (W/2, 430), '倪海厦伤寒论', 96, (245,238,222), bold=True,
                  alpha=alpha, spacing=14)
        d.line([(W/2-170,512),(W/2+170,512)], fill=GOLD+(int(alpha*0.85),), width=2)
        draw_text(d, (W/2, 572), '第一集 · 六经是什么', 48, GOLD, alpha=alpha, spacing=10)
    # finale title
    fa = smooth(88.0, 88.8, t)
    if fa > 0.02:
        alpha = int(255*fa)
        draw_text(d, (W/2, 400), '下一集', 72, (245,238,222), bold=True,
                  alpha=alpha, spacing=20)
        draw_text(d, (W/2, 500), '太阳病 · 桂枝汤', 58, GOLD, bold=True, alpha=alpha, spacing=10)
    # subtitle bar
    s, alpha_f = subtitle_at(t)
    if s and alpha_f > 0.02:
        alpha = int(255*alpha_f)
        draw_text(d, (W/2, H-215), s, 47, (240,242,248), alpha=alpha, spacing=5)
        d.line([(W/2-46,H-262),(W/2+46,H-262)], fill=GOLD+(int(alpha*0.8),), width=2)
    # footer
    fo = smooth(84, 86, t)
    if fo > 0.02:
        draw_text(d, (W/2, H-72), '穴位数据 Acu361 (CC BY-SA 4.0) · 传统文化科普，不构成医疗建议', 23,
                  (160,172,196), alpha=int(200*fo), spacing=3)

# ---------------------------------------------------------------- audio
def make_audio(path):
    sr = 44100; n = int(DUR*sr)
    t = np.arange(n)/sr
    audio = np.zeros((n,2), np.float32)
    # pentatonic pad chords shifting per section: C G A F-ish roots
    sections = [(0,10,130.81),(10,20,146.83),(20,41,164.81),(41,62,146.83),(62,82,196.0),(82,90,130.81)]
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
    for start in np.arange(0.5, 10, 1.6):
        i0 = int(start*sr); L = int(0.5*sr)
        tt = np.arange(L)/sr
        env = np.exp(-tt*7)
        audio[i0:i0+L] += (0.20*env*np.sin(2*math.pi*55*tt))[:,None]
    # plucks: quadrant starts, meridian ignitions, finale
    scale = [261.63,293.66,329.63,392.0,440.0,523.25,587.33,659.25,784.0,880.0]
    events = [(4.0,2),(8.0,4)]
    for i,(t0,dt,nm,mean,mer) in enumerate(POINT_EVENTS):
        events.append((t0, i%10))
    events += [(20,0),(27,1),(34,2),(41,3),(48,4),(55,5),(62,7),(70,9),(74,8),(78,7),(82,5),(88.2,4)]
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
            p = os.path.join(here, f'shltest-{tt:05.1f}.png')
            img.save(p); print(p)
    elif mode == 'segment':
        render_segment(float(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
    elif mode == 'full':
        seg_dir = os.path.join(here, 'segments_shanghanlun_ep01'); os.makedirs(seg_dir, exist_ok=True)
        bounds = [(0,22.5),(22.5,45),(45,67.5),(67.5,90)]
        procs = []
        for i,(a,b) in enumerate(bounds):
            out = os.path.join(seg_dir, f'seg{i}.mp4')
            procs.append(subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), 'segment',
                 str(a), str(b), out]))
        audio_path = os.path.join(here, 'audio_shanghanlun_ep01.wav')
        make_audio(audio_path)
        for p in procs: p.wait()
        lst = os.path.join(seg_dir, 'list.txt')
        with open(lst,'w') as f:
            for i in range(4): f.write(f"file 'seg{i}.mp4'\n")
        final = os.path.expanduser('~/workspace/your_files/shanghanlun-ep01.mp4')
        subprocess.run(['ffmpeg','-y','-f','concat','-safe','0','-i',lst,
                        '-i',audio_path,'-c:v','copy','-c:a','aac','-b:a','160k',
                        '-shortest', final], check=True)
        print('FINAL', final)
