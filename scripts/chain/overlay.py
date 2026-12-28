"""python overlay.py NAME OUT [pictures] : the model's outlines (skin without hair, ears, lid openings, creases of nose and mouth by depth steps) in green over the video, the marks read by eye in red"""
import sys,json,numpy as np,cv2; from ras import *; from person import get
d,S=get(sys.argv[1]); C=json.load(open(d+'/cams.json')); cap=cv2.VideoCapture(S['face']); MK=json.load(open(d+'/marks.json')); G=S['refit']; ks=[int(k) for k in sys.argv[3].split(',')] if len(sys.argv)>3 else [0,93,108,126,234]
z=np.load(d+'/m/parts/Face_Portrait.npz'); P=z['P']*1000.; T=z['T'].astype(np.int64); E=np.load(d+'/m/parts/Face_Auricle_L.npz'); Er=np.load(d+'/m/parts/Face_Auricle_R.npz'); o=[]
for k in ks:
    c=C['h%03d'%k]; c['at']=np.array(c['at']); cap.set(cv2.CAP_PROP_POS_FRAMES,k); v=cap.read()[1]
    for A,B_ in ((P,T),(E['P']*1000.,E['T'].astype(np.int64)),(Er['P']*1000.,Er['T'].astype(np.int64))):
        if A is not P and k and A[:,0].mean()<0: continue
        I,_,Z=raster(project(A,c),B_,1440,1080,False); m=np.uint8(I>=0); cs,_=cv2.findContours(m,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE); cv2.drawContours(v,[q for q in cs if len(q)>30],-1,(0,220,0),1,cv2.LINE_AA)
        if A is P: Zn=np.where(m>0,Z,np.nan); st=np.zeros_like(m); dx=np.abs(Zn[:,1:]-Zn[:,:-1])>2.2; dy=np.abs(Zn[1:]-Zn[:-1])>2.2; st[:,1:]|=dx; st[1:]|=dy; v[st>0]=(0,220,0)
    L=[MK[w].get(str(k)) for w in ('far','jaw','ear')]
    if k==0: L=[[[l,y] for y,l,r in G['edge']],[[r,y] for y,l,r in G['edge']]]
    for l in L:
        if l: cv2.polylines(v,[np.int32(np.array(l)*1.5)],False,(0,0,255),1,cv2.LINE_AA)
    pts={**(G['px'] if k==0 else {}),**MK['pts'].get(str(k),{})}
    for q in pts.values(): cv2.circle(v,tuple(int(a*1.5) for a in q),3,(0,0,255),-1)
    o.append(v[430:1050,200:880])
cv2.imwrite(sys.argv[2],np.hstack(o))
