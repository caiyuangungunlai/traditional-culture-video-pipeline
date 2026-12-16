#!/usr/bin/env python3
"""人纪·针灸大成第3集《十二经络与脏腑》真骨骼+内脏版整集(v2,无旁白) ~90s 1080x1920 30fps.
数据: Acu361 v1.0.1 (skin.glb + bone.glb + meridians.json + points.json), CC BY-SA 4.0,
人体源自 Z-Anatomy / BodyParts3D. bone.glb 自 github.com/Elwyn921/Acu361 下载,
sha256 与 manifest.json 一致 (7b94242c...). 只用数据文件,未运行外部代码.
风格对标医学教学软件: 浅米背景/半透明皮肤/骨骼内层/金黄主线+细红伴行/黑字穴名/沿经追踪.
organ.glb 自 github.com/Elwyn921/Acu361 下载, sha256 与 manifest 一致 (24663705...), CC BY-SA 4.0. 无人声旁白,仅五声音阶背景音乐."""
import json, math, os, struct, subprocess, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W,H=1080,1920; FPS=30; DUR=90.0
DATA=os.path.join(os.path.dirname(os.path.abspath(__file__)),'data','acu361')
SERIF_B="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
SANS="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
SANS_B="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
rng=np.random.default_rng(20261216)
SCALE=0.001

def load_glb_meshes(fname):
    data=open(os.path.join(DATA,fname),'rb').read()
    clen,_=struct.unpack('<II',data[12:20]); gltf=json.loads(data[20:20+clen])
    off=20+clen; blen,_=struct.unpack('<II',data[off:off+8])
    binchunk=data[off+8:off+8+blen]
    def acc(i):
        a=gltf['accessors'][i]; bv=gltf['bufferViews'][a['bufferView']]
        comp={5126:np.float32,5125:np.uint32,5123:np.uint16}[a['componentType']]
        nc={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]
        s=bv.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(binchunk,dtype=comp,count=a['count']*nc,offset=s).reshape(a['count'],nc)
    Vs,Ns,Fs=[],[],[]; voff=0
    for mesh in gltf['meshes']:
        prim=mesh['primitives'][0]
        v=acc(prim['attributes']['POSITION']).astype(np.float64)*SCALE
        n=acc(prim['attributes']['NORMAL']).astype(np.float64)
        f=acc(prim['indices']).reshape(-1,3).astype(np.int64)+voff
        Vs.append(v); Ns.append(n); Fs.append(f); voff+=len(v)
    return np.vstack(Vs),np.vstack(Ns),np.vstack(Fs)

SKIN_V,SKIN_N,SKIN_F=load_glb_meshes('skin.glb')
BONE_V,BONE_N,BONE_F=load_glb_meshes('bone.glb')
from scipy.spatial import cKDTree
TREE=cKDTree(SKIN_V)
def surf_normals(pts):
    _,ii=TREE.query(pts); n=SKIN_N[ii].copy()
    ln=np.linalg.norm(n,axis=1,keepdims=True); ln[ln==0]=1
    return (n/ln).astype(np.float32)

def sample_surface(V,N,F,n,ymin=None):
    v0,v1,v2=V[F[:,0]],V[F[:,1]],V[F[:,2]]
    area=0.5*np.linalg.norm(np.cross(v1-v0,v2-v0),axis=1)
    if ymin is not None:
        area=np.where(v0[:,1]>ymin,area,0)
    tri=rng.choice(len(F),size=n,p=area/area.sum())
    r1=np.sqrt(rng.uniform(0,1,n))[:,None]; r2=rng.uniform(0,1,n)[:,None]
    a,b,c=1-r1,r1*(1-r2),r1*r2
    P=a*v0[tri]+b*v1[tri]+c*v2[tri]
    Nn=a*N[F[tri,0]]+b*N[F[tri,1]]+c*N[F[tri,2]]
    ln=np.linalg.norm(Nn,axis=1,keepdims=True); ln[ln==0]=1
    return P.astype(np.float32),(Nn/ln).astype(np.float32)

# bone point cloud: global + extra density upper body (close-up arm/chest)
BP1,BN1=sample_surface(BONE_V,BONE_N,BONE_F,600000)
BP2,BN2=sample_surface(BONE_V,BONE_N,BONE_F,500000,ymin=0.92)
BONE_P=np.vstack([BP1,BP2]); BONE_PN=np.vstack([BN1,BN2])
del BONE_V,BONE_N,BONE_F,BP1,BP2,BN1,BN2

# ---------------- organs ----------------
def load_glb_named(fname):
    data=open(os.path.join(DATA,fname),'rb').read()
    clen,_=struct.unpack('<II',data[12:20]); gltf=json.loads(data[20:20+clen])
    off=20+clen; blen,_=struct.unpack('<II',data[off:off+8])
    binchunk=data[off+8:off+8+blen]
    def acc(i):
        a=gltf['accessors'][i]; bv=gltf['bufferViews'][a['bufferView']]
        comp={5126:np.float32,5125:np.uint32,5123:np.uint16}[a['componentType']]
        nc={'SCALAR':1,'VEC2':2,'VEC3':3}[a['type']]
        st=bv.get('byteOffset',0)+a.get('byteOffset',0)
        return np.frombuffer(binchunk,dtype=comp,count=a['count']*nc,offset=st).reshape(a['count'],nc)
    out=[]
    for mesh in gltf['meshes']:
        prim=mesh['primitives'][0]
        v=acc(prim['attributes']['POSITION']).astype(np.float64)*SCALE
        n=acc(prim['attributes']['NORMAL']).astype(np.float64)
        f=acc(prim['indices']).reshape(-1,3).astype(np.int64)
        out.append((mesh.get('name',''),v,n,f))
    return out

def organ_color(name):
    n=name.lower()
    if any(k in n for k in ['heart','atrium','ventricle','valve','papillary','coronary','aorta','pulmonary trunk']): return (226,138,130)
    if 'lung' in n or 'bronch' in n or 'trachea' in n or 'pleura' in n: return (244,188,180)
    if 'liver' in n or 'gallbladder' in n: return (214,146,124)
    if 'kidney' in n or 'suprarenal' in n or 'ureter' in n: return (224,152,140)
    if 'spleen' in n or 'pancreas' in n: return (234,172,152)
    if any(k in n for k in ['stomach','intestine','colon','duodenum','jejunum','ileum','cecum','rectum','esophagus','pharynx','larynx']): return (246,200,178)
    if 'bladder' in n: return (236,196,150)
    return (240,182,168)

_ops,_ons,_ocs=[],[],[]
for _name,_v,_n,_f in load_glb_named('organ.glb'):
    if len(_f)==0: continue
    _ln=_name.lower()
    if any(k in _ln for k in ['lymph','penis','testis','testes','prostate','scrotum','epididymis','ductus deferens','seminal','urethra','glans','prepuce','corpus']): continue
    _area=0.5*np.linalg.norm(np.cross(_v[_f[:,1]]-_v[_f[:,0]],_v[_f[:,2]]-_v[_f[:,0]]),axis=1).sum()
    _cnt=int(np.clip(_area*900000,0,40000))
    _p,_pn=sample_surface(_v,_n,_f,_cnt)
    _ops.append(_p); _ons.append(_pn)
    _ocs.append(np.tile(np.array(organ_color(_name),np.uint8),(_cnt,1)))
ORGAN_P=np.vstack(_ops); ORGAN_PN=np.vstack(_ons); ORGAN_C=np.vstack(_ocs)
_keep=(ORGAN_P[:,1]>=0.86)&(ORGAN_P[:,1]<=1.52)  # torso organs only: no pelvis/genital, no face
ORGAN_P,ORGAN_PN,ORGAN_C=ORGAN_P[_keep],ORGAN_PN[_keep],ORGAN_C[_keep]
print('organ points',len(ORGAN_P),flush=True)


# ---------------- meridians ----------------
MER=json.load(open(os.path.join(DATA,'meridians.json')))['meridians']
POINTS=json.load(open(os.path.join(DATA,'points.json')))['points']
# 子午流注顺序: code, 经名, 脏腑, 时辰, 推荐方位角(deg, 0=正面)
TOUR=[
 ('LU','手太阴肺经','肺','寅时',28),('LI','手阳明大肠经','大肠','卯时',-32),
 ('ST','足阳明胃经','胃','辰时',16),('SP','足太阴脾经','脾','巳时',-20),
 ('HT','手少阴心经','心','午时',30),('SI','手太阳小肠经','小肠','未时',-38),
 ('BL','足太阳膀胱经','膀胱','申时',168),('KI','足少阴肾经','肾','酉时',-16),
 ('PC','手厥阴心包经','心包','戌时',30),('TE','手少阳三焦经','三焦','亥时',-40),
 ('GB','足少阳胆经','胆','子时',72),('LR','足厥阴肝经','肝','丑时',-18),
]
def densify(pts,n=700):
    pts=np.array(pts,np.float64)*SCALE
    d=np.linalg.norm(np.diff(pts,axis=0),axis=1); cum=np.concatenate([[0],np.cumsum(d)])
    if cum[-1]==0: return pts
    s=np.linspace(0,cum[-1],n)
    P=np.stack([np.interp(s,cum,pts[:,k]) for k in range(3)],axis=1)
    for _ in range(3):  # Chaikin corner-cutting, endpoints kept
        Q=np.empty((len(P)*2,3)); Q[0]=P[0]; Q[-1]=P[-1]
        Q[1:-1:2]=P[:-1]*0.75+P[1:]*0.25; Q[2:-1:2]=P[:-1]*0.25+P[1:]*0.75
        P=Q[::2] if len(Q)>2*n else Q
    return P
LINES={}   # code -> list of (pts, red_pts) both sides
for code,_,_,_,_ in TOUR:
    segs=[]
    for side in ('L','R'):
        for raw in MER[code]['lines'][side]:
            P=densify(raw['points'],600)
            N=surf_normals(P); P=P+N*0.004
            tang=np.gradient(P,axis=0); tang/=np.linalg.norm(tang,axis=1,keepdims=True)
            sidev=np.cross(N,tang); sidev/=np.linalg.norm(sidev,axis=1,keepdims=True)
            segs.append((P.astype(np.float32),(P+sidev*0.006+N*0.001).astype(np.float32)))
    LINES[code]=segs
# PC left main line for close-up tracking
PC=max([s[0] for s in LINES['PC']],key=lambda p:p[:,0].mean())
PC_RED=max([s[1] for s in LINES['PC']],key=lambda p:p[:,0].mean())
PC_NAMES=['天池','天泉','曲泽','郄门','间使','内关','大陵','劳宫','中冲']
def acu(code,name=None,side='L',first=True):
    q=[x for x in POINTS if x['meridian']==code and x['side']==side and (name is None or x['name_zh']==name)]
    q.sort(key=lambda x:x['index'])
    x=q[0] if first else q[-1]
    p=np.array(x['pos'],np.float64)*SCALE
    return x['name_zh'],x['code'],(p+surf_normals(p[None,:])[0]*0.006).astype(np.float32)
PC_ACU=[acu('PC',nm) for nm in PC_NAMES]
PC_FRAC=[int(np.argmin(np.linalg.norm(PC-p,axis=1)))/(len(PC)-1) for _,_,p in PC_ACU]
TOUR_ENDS={code:(acu(code,first=True),acu(code,first=False)) for code,_,_,_,_ in TOUR}
TOUR_FOCUS={}
for code,_,_,_,_ in TOUR:
    allp=np.vstack([s[0] for s in LINES[code]])
    TOUR_FOCUS[code]=(allp.mean(axis=0), float(np.ptp(allp[:,1])))

def smooth(a,b,x):
    x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def ease(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def lerp(a,b,f): return a*(1-f)+b*f

# camera poses: (target, az_deg, el_deg, radius)
FULL=(np.array([0,0.87,0.0]),16,2,2.62)
def tour_pose(i):
    code,_,_,_,az=TOUR[i]; focus,span=TOUR_FOCUS[code]
    tgt=focus.copy(); tgt[1]=np.clip(tgt[1],0.45,1.25)
    rad=float(np.clip(span*1.15,0.95,1.85))
    return (tgt,az,4,rad)
def pc_pose(u):
    idx=u*(len(PC)-1); i0=int(idx); i1=min(i0+1,len(PC)-1); f=idx-i0
    focus=PC[i0]*(1-f)+PC[i1]*f
    return (focus.astype(np.float64),26,6,0.62)
def blend_pose(p1,p2,f):
    # shortest-arc azimuth
    d=((p2[1]-p1[1]+180)%360)-180
    return (lerp(p1[0],p2[0],f),p1[1]+d*f,lerp(p1[2],p2[2],f),lerp(p1[3],p2[3],f))

def camera(t):
    if t<10:   # opening: slow orbit full body
        f=smooth(0,10,t)
        pose=(np.array([0,0.90,0.0]),lerp(26,-16,f),3,lerp(2.98,2.72,f))
    elif t<40: # tour 12 x 2.5s
        i=min(11,int((t-10)/2.5)); lt=(t-10)-i*2.5
        prev=FULL if i==0 else tour_pose(i-1)
        cur=tour_pose(i)
        pose=blend_pose(prev,cur,ease(lt/1.1)) if lt<1.1 else cur
        # gentle drift while holding
        pose=(pose[0],pose[1]+3*math.sin(lt*1.2),pose[2],pose[3])
    elif t<75: # PC close-up tracking
        u=ease((t-41.5)/31.0)
        wide=(np.array([0.14,1.18,0.03]),28,5,1.25)
        pose=blend_pose(wide,pc_pose(u),smooth(40,42.5,t))
        if t>72.5:
            pose=blend_pose(pose,(np.array([0.16,1.05,0.03]),24,5,1.15),smooth(72.5,75,t))
    else:      # closing pull-back
        f=smooth(75,79,t)
        pose=blend_pose((np.array([0.16,1.05,0.03]),24,5,1.15),
                        (FULL[0],lerp(-14,18,smooth(79,90,t)),3,2.58),f)
    target,az,el,rad=pose
    az,el=math.radians(az),math.radians(el)
    eye=target+rad*np.array([math.sin(az)*math.cos(el),math.sin(el),math.cos(az)*math.cos(el)])
    fwd=target-eye; fwd/=np.linalg.norm(fwd)
    right=np.cross(fwd,[0,1,0]); right/=np.linalg.norm(right)
    up=np.cross(right,fwd)
    return eye,right,up,fwd

FOCAL=(H/2)/math.tan(math.radians(21))
def project(P,eye,right,up,fwd):
    rel=P-eye; z=rel@fwd; x=rel@right; y=rel@up
    ok=z>0.08
    sx=W/2+FOCAL*np.divide(x,z,out=np.zeros_like(x),where=ok)
    sy=H/2-FOCAL*np.divide(y,z,out=np.zeros_like(y),where=ok)
    return sx,sy,z,ok

BG_TOP=np.array([247,241,230],float); BG_BOT=np.array([234,223,203],float)
LIGHT=np.array([-0.45,0.75,0.65]); LIGHT/=np.linalg.norm(LIGHT)
import ctypes
_lib=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ep03_raster_v2.so'))
_lib.bone_render.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]+[ctypes.c_double]*13+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
_lib.skin_render.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
_lib.organ_render.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]+[ctypes.c_double]*13+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
_BG=None
def bg_img():
    global _BG
    if _BG is None:
        grad=np.linspace(0,1,H)[:,None,None]
        _BG=np.clip((BG_TOP[None,None,:]*(1-grad)+BG_BOT[None,None,:]*grad)*np.ones((H,W,1)),0,255).astype(np.uint8)
    return _BG.copy()

def render_bone_layer(eye,right,up,fwd):
    img=bg_img(); zbuf=np.full(H*W,1e9,np.float32)
    _lib.bone_render(BONE_P.ctypes.data,BONE_PN.ctypes.data,len(BONE_P),
        eye[0],eye[1],eye[2],right[0],right[1],right[2],up[0],up[1],up[2],
        fwd[0],fwd[1],fwd[2],FOCAL,W,H,img.ctypes.data,zbuf.ctypes.data)
    _lib.organ_render(ORGAN_P.ctypes.data,ORGAN_PN.ctypes.data,ORGAN_C.ctypes.data,len(ORGAN_P),
        eye[0],eye[1],eye[2],right[0],right[1],right[2],up[0],up[1],up[2],
        fwd[0],fwd[1],fwd[2],FOCAL,W,H,img.ctypes.data,zbuf.ctypes.data)
    return Image.fromarray(img)

def render_skin_overlay(base_img,eye,right,up,fwd):
    V,F=SKIN_V,SKIN_F
    sx,sy,z,ok=project(V,eye,right,up,fwd)
    cent=V[F].mean(axis=1); tri_z=z[F].mean(axis=1)
    fn=SKIN_N[F].mean(axis=1); fn/=np.linalg.norm(fn,axis=1,keepdims=True)
    view=eye-cent; view/=np.linalg.norm(view,axis=1,keepdims=True)
    ndv=np.sum(fn*view,axis=1)
    lam=np.clip(fn@LIGHT,0,1)
    front=ndv>0
    col=np.zeros((len(F),3))
    col[front]=[240,208,182]; col[~front]=[228,198,174]
    shade=0.76+0.34*lam
    fres=np.power(1-np.abs(ndv),2.2)
    col=col*shade[:,None]*(1-0.26*fres[:,None])
    col+=np.array([255,244,226])*(0.07*np.power(lam,3))[:,None]
    alpha=np.where(front,118,64).astype(float)        # translucent: bone shows through
    # pelvis modesty band: opaque soft cloth tone
    pel=(cent[:,1]>0.65)&(cent[:,1]<1.04)&(np.abs(cent[:,0])<0.21)
    col[pel]=[235,224,205]; alpha[pel]=255
    # cull offscreen triangles
    tx,ty=sx[F],sy[F]
    vis=ok[F].all(axis=1)&(tx.max(axis=1)>-20)&(tx.min(axis=1)<W+20)&(ty.max(axis=1)>-20)&(ty.min(axis=1)<H+20)
    order=np.argsort(-tri_z[vis]); Fv=np.ascontiguousarray(F[vis][order])
    colv=np.clip(col[vis][order],0,255).astype(np.uint8)
    alphav=np.clip(alpha[vis][order],0,255).astype(np.uint8)
    img=np.ascontiguousarray(np.asarray(base_img)).copy()
    _lib.skin_render(sx.astype(np.float32).ctypes.data,sy.astype(np.float32).ctypes.data,
        Fv.ctypes.data,colv.ctypes.data,alphav.ctypes.data,len(Fv),W,H,img.ctypes.data)
    return Image.fromarray(img)

_font={}
def font(path,size):
    if (path,size) not in _font: _font[(path,size)]=ImageFont.truetype(path,size)
    return _font[(path,size)]

def draw_line(d,P,eye,right,up,fwd,color,width,alpha=255,frac=1.0,step=3):
    n=max(2,int(len(P)*frac)); P=P[:n:step]
    sx,sy,z,ok=project(P,eye,right,up,fwd)
    pts=[(float(sx[i]),float(sy[i])) for i in range(len(P)) if ok[i] and -60<sx[i]<W+60 and -60<sy[i]<H+60]
    if len(pts)>1: d.line(pts,fill=color+(alpha,),width=width,joint='curve')

def draw_meridian(d,code,eye,right,up,fwd,highlight,frac=1.0):
    for P,PR in LINES[code]:
        if highlight:
            draw_line(d,PR,eye,right,up,fwd,(198,52,44),3,190,frac)
            draw_line(d,P,eye,right,up,fwd,(255,196,0),8,80,frac)
            draw_line(d,P,eye,right,up,fwd,(245,176,0),4,255,frac)
        else:
            draw_line(d,P,eye,right,up,fwd,(196,164,96),2,64,frac,step=7)

def label_point(d,p,nm,code,eye,right,up,fwd,a,side=1,big=40):
    if a<=0.02: return
    n=surf_normals(p[None,:].astype(np.float64))[0]
    if np.dot(n,eye-p)<0.02: return
    sx,sy,z,ok=project(p[None,:],eye,right,up,fwd)
    if not ok[0]: return
    x,y=float(sx[0]),float(sy[0])
    if not(-40<x<W+40 and 185<y<H+40): return
    al=int(255*a)
    d.ellipse([x-5,y-5,x+5,y+5],fill=(180,30,24,al),outline=(255,255,255,al),width=2)
    lx=x+18*side; anchor='lm' if side>0 else 'rm'
    if lx>W-170: lx,anchor=x-18,'rm'
    if lx<170: lx,anchor=x+18,'lm'
    d.text((lx,y),nm,font=font(SANS_B,big),fill=(26,24,22,al),anchor=anchor,
           stroke_width=3,stroke_fill=(247,241,230,al))
    if code:
        d.text((lx,y+big*0.85),code,font=font(SANS,24),fill=(110,100,88,al),anchor=anchor,
               stroke_width=2,stroke_fill=(247,241,230,al))

SUBTITLES=[
 (0.6,4.6,'人纪 · 针灸大成 · 第三集'),
 (4.6,9.8,'十二经络，内属于脏腑，外络于肢节'),
 (10.4,17.2,'寅时肺经，卯时大肠，辰时胃经，巳时脾经'),
 (17.2,24.6,'午时心经，未时小肠，申时膀胱，酉时肾经'),
 (24.6,32.0,'戌时心包，亥时三焦，子时胆经，丑时肝经'),
 (32.0,39.6,'十二时辰，气血依次流注，如环无端'),
 (40.6,47.0,'手厥阴心包经，起于胸中，出属心包络'),
 (47.0,53.6,'下膈，历络三焦；循胸出胁，下腋三寸'),
 (53.6,60.4,'上抵腋下，循臑内，行太阴、少阴之间'),
 (60.4,67.0,'入肘中，下臂，行两筋之间，入掌中'),
 (67.0,72.4,'循中指，出其端'),
 (72.4,79.0,'天池至中冲，九穴相连'),
 (79.0,84.6,'十二经络，表里相合，循环往复'),
 (84.6,89.6,'下一集：手太阴肺经'),
]
def subtitle_at(t):
    for a,b,s in SUBTITLES:
        if a<=t<b: return s,min(smooth(a,a+0.4,t),smooth(b,b-0.4,t))
    return None,0

def render_frame(t):
    eye,right,up,fwd=camera(t)
    img=render_bone_layer(eye,right,up,fwd)
    img=img.filter(ImageFilter.GaussianBlur(1.1))
    img=render_skin_overlay(img,eye,right,up,fwd)
    ov=Image.new('RGBA',(W,H),(0,0,0,0)); d=ImageDraw.Draw(ov)
    if t<10:      # opening: meridians light up in sequence
        for i,(code,_,_,_,_) in enumerate(TOUR):
            a=smooth(1.2+i*0.62,1.9+i*0.62,t)
            if a>0: draw_meridian(d,code,eye,right,up,fwd,highlight=a>0.55,frac=max(a,0.02))
        ta=smooth(0.4,1.4,t)*(1-smooth(8.6,9.8,t))
        if ta>0:
            al=int(255*ta)
            d.text((W/2,104),'人纪 · 针灸大成',font=font(SERIF_B,64),fill=(38,34,30,al),anchor='mm')
            d.text((W/2,182),'第三集 · 十二经络与脏腑',font=font(SERIF_B,52),fill=(120,84,30,al),anchor='mm')
            d.line([(W/2-260*ta,228),(W/2+260*ta,228)],fill=(198,150,40,al),width=3)
            d.text((W/2,268),'内属脏腑 · 外络肢节',font=font(SANS,30),fill=(120,108,92,al),anchor='mm')
    elif t<40:    # tour
        i=min(11,int((t-10)/2.5)); lt=(t-10)-i*2.5
        code,name,organ,shichen,_=TOUR[i]
        for c,_,_,_,_ in TOUR:
            if c!=code: draw_meridian(d,c,eye,right,up,fwd,highlight=False)
        draw_meridian(d,code,eye,right,up,fwd,highlight=True,frac=ease(lt/1.6))
        a=smooth(0.25,0.8,lt)*(1-smooth(2.25,2.5,lt))
        if a>0:
            al=int(255*a)
            d.text((56,72),name,font=font(SERIF_B,56),fill=(38,34,30,al),anchor='lm')
            d.text((58,126),f'内属{organ} · {shichen}流注',font=font(SANS,29),fill=(120,108,92,al),anchor='lm')
            d.line([(58,156),(58+430*a,156)],fill=(198,150,40,al),width=3)
        (n1,c1,p1),(n2,c2,p2)=TOUR_ENDS[code]
        label_point(d,p1,n1,c1,eye,right,up,fwd,a,side=1,big=36)
        label_point(d,p2,n2,c2,eye,right,up,fwd,a,side=-1,big=36)
    elif t<75:    # PC close-up
        u=ease((t-41.5)/31.0)
        for c,_,_,_,_ in TOUR:
            if c!='PC': draw_meridian(d,c,eye,right,up,fwd,highlight=False)
        draw_meridian(d,'PC',eye,right,up,fwd,highlight=True)
        pi=int(u*(len(PC)-1)); seg=PC[max(0,pi-26):pi+2]
        if len(seg)>1: draw_line(d,seg,eye,right,up,fwd,(255,226,120),6,230)
        for k,(nm,code,p) in enumerate(PC_ACU):
            a=smooth(PC_FRAC[k]-0.05,PC_FRAC[k]+0.03,u) if t<72.5 else 1.0
            label_point(d,p,nm,code,eye,right,up,fwd,a,side=1 if k%2==0 else -1,big=40)
        ta=smooth(40.3,41.3,t)*(1-smooth(73.8,74.8,t))
        if ta>0:
            al=int(255*ta)
            d.text((56,72),'手厥阴心包经',font=font(SERIF_B,56),fill=(38,34,30,al),anchor='lm')
            d.text((58,126),'起于胸中 · 出属心包络 · 循臂内入掌中至中指',
                   font=font(SANS,27),fill=(120,108,92,al),anchor='lm')
            d.line([(58,156),(58+520*ta,156)],fill=(198,150,40,al),width=3)
    else:         # closing: all lit
        for i,(code,_,_,_,_) in enumerate(TOUR):
            draw_meridian(d,code,eye,right,up,fwd,highlight=True)
        ta=smooth(80,81.5,t)
        if ta>0:
            al=int(255*ta)
            d.text((W/2,110),'十二经络 · 如环无端',font=font(SERIF_B,58),fill=(38,34,30,al),anchor='mm')
            d.text((W/2,182),'下一集：手太阴肺经',font=font(SANS_B,38),fill=(120,84,30,al),anchor='mm')
    s,sa=subtitle_at(t)
    if s:
        al=int(255*sa)
        d.rounded_rectangle([W/2-430,H-212,W/2+430,H-128],radius=18,fill=(30,26,22,int(150*sa)))
        d.text((W/2,H-170),s,font=font(SANS_B,38),fill=(250,246,238,al),anchor='mm')
    d.text((W-40,H-46),'经络穴位：Acu361 数据 · 文化教学演示',font=font(SANS,22),
           fill=(140,128,110,200),anchor='rm')
    return Image.alpha_composite(img.convert('RGBA'),ov).convert('RGB')

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'test'
    if mode=='test':
        for t in [float(x) for x in sys.argv[2:]] or [5,16,55,82]:
            t0=time.time(); render_frame(t).save(f'/tmp/ep03-test-{t}.png')
            print('frame',t,f'{time.time()-t0:.2f}s',flush=True)
    elif mode=='segment':
        f0,f1,out=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
        ff=subprocess.Popen(['ffmpeg','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{W}x{H}','-r',str(FPS),'-i','-','-an',
            '-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-preset','medium',out],
            stdin=subprocess.PIPE,stderr=subprocess.DEVNULL)
        for i in range(f0,f1):
            ff.stdin.write(render_frame(i/FPS).tobytes())
            if i%150==0: print(out,i,'/',f1,flush=True)
        ff.stdin.close(); ff.wait(); print('done',out,flush=True)
