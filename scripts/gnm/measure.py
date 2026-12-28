"""measure.py NAME (after align.py and a base head in NAME/base) : outline, eye opening, nose and lips of GNM and ours against the video, px of 1080 x 1440 (3.84 px a mm)"""
from g import *
M=G(); O=[ours(n) for n in ('Face_Portrait','Skin_Neck')]; OG=[ours('Face_Globe_'+s) for s in 'LR']; vs=np.zeros(0)
sk=np.where(M.tile==1001)[0]; Wn=M.z['W'][0]; fa=np.where((M.tile==1001)&((Wn<.35)&~M.g('ears')&~M.g('mouth_sock')&~M.g('eye_sockets'))[M.T].all(1))[0]; ey=np.isin(M.tile,(1003,1005,1002,1004))
def rows(m,right=False): return np.where(m.any(1),(m.shape[1]-1-m[:,::-1].argmax(1)) if right else m.argmax(1),-1)
def gmask(k,frame): P=M.mm(M.z['bind'][M.F.index(frame)]); Q=project(P,cam(k)); return raster(Q,M.T[sk],1440,1080,False),raster(Q,M.T[ey],1440,1080,False),P,Q
def omask(k,neck=True): return [raster(project(P,cam(k)),T,1440,1080,False) for P,T,_ in O[:2 if neck else 1]],[raster(project(P,cam(k)),T,1440,1080,False) for P,T,_ in OG]
def vid(k):
    im=pic(k); l=cv2.cvtColor(np.float32(cv2.GaussianBlur(im,(0,0),1.2)/255),cv2.COLOR_BGR2LAB); bg=np.median(l[600:900,5:40].reshape(-1,3),0); d=np.linalg.norm((l-bg)*[.5,1,1],axis=2); return (d>9).argmax(1)
res={}
for k,ra in ((V90,tuple(HN['rows90'])),(V45,tuple(HN['rows45']))):
    v=vid(k); (I,_,_),_,P,Q=gmask(k,k); gm=rows(I>=0); (a,b),_=omask(k); om=rows((a[0]>=0)|(b[0]>=0)); r=np.arange(*ra); im=pic(k)
    for n,m in (('GNM',gm),('ours',om)): e=(m-v)[r]; print('picture',k,n,'outline mean abs %.1f, bias %+.1f, worst %d at row %d'%(abs(e).mean(),e.mean(),abs(e).max(),r[abs(e).argmax()]))
    if k==V90: print('  parts (bridge, tip, nose base, upper lip, lower lip, hollow, chin): '+' | '.join('%s '%n+' '.join('%+.0f'%np.median((m-v)[a_:b_]) for a_,b_ in ((560,630),(630,690),(690,735),(735,780),(780,820),(820,850),(850,915))) for n,m in (('GNM',gm),('ours',om))))
    for y in r: cv2.circle(im,(int(v[y]),int(y)),0,(0,0,255),-1); im[y,max(gm[y],0)]=(0,255,0); im[y,max(om[y],0)]=(255,160,0)
    res[k]=im
# front: jaw rows read by hand (720 px), lids, nose, lips
ed=np.array(PJ['refit']['edge'])*1.5; (I,_,_),(E,_,Ze),P,Q=gmask(V0,V0); (I1,_,Zs),_,_,_=gmask(V0,V0); (a,b),gl=omask(V0); im=pic(V0)
gI=I>=0; # the jaw's edge is an inner line in front of the neck: take the surface nearer than the neck
def jaw(I,Z):  # widest place of the face skin in front of -20 mm
    m=(I>=0)&(Z>-25); return rows(m),rows(m,True)
If,_,Zf=raster(Q,M.T[fa],1440,1080,False); ga=jaw(If,Zf); oa=jaw(a[0],a[2])
for n,(l,r) in (('GNM',ga),('ours',oa)): d=np.array([[l[int(y)]-x0,r[int(y)]-x1] for y,x0,x1 in ed[:-3]]); print('front jaw/cheek',n,'left',d[:,0].round().astype(int),'right',d[:,1].round().astype(int),'mean abs %.1f'%abs(d).mean())
cg=[np.where((If>=0)&(Zf>-25)&(np.abs(np.arange(1080)-540)<30))[0].max(),np.where((a[0]>=0)&(a[2]>-25)&(np.abs(np.arange(1080)-540)<30))[0].max()]; print('chin row video 984, GNM %d, ours %d'%tuple(cg))
for s in 'LR':
    lid=PJ['refit']['lids'][s]; pu,pl=np.array(lid['up'])*1.5,np.array(lid['low'])*1.5
    for n,m in (('GNM',(E>=0)&(Ze>Zs)),('ours',np.logical_or.reduce([(q[0]>=0)&(q[2]>a[2]) for q in gl]))):
        du=[];dl=[]
        for (x,y),A in [(p,du) for p in pu[1:-1]]+[(p,dl) for p in pl[1:-1]]:
            col=np.where(m[:,int(round(x))])[0]; A.append((col.min() if A is du else col.max())-y if len(col) else np.nan)
        xs=np.where(m[:, :540].any(0) if x<540 else m[:,540:].any(0))[0]+(0 if x<540 else 540); print('lids',s,n,'upper',np.round(du).tolist(),'lower',np.round(dl).tolist(),'corners off %+d %+d'%(xs.min()-min(pu[0,0],pu[-1,0]),xs.max()-max(pu[0,0],pu[-1,0])))
        cn,_=cv2.findContours(np.uint8(m),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(im,cn,-1,(0,255,0) if n=='GNM' else (255,160,0),1)
for l,r,co in ((*ga,(0,255,0)),(*oa,(255,160,0))):
    for y in range(560,985): im[y,l[y]]=co; im[y,r[y]]=co
    
res[V0]=im
for k in res: cv2.putText(res[k],'video red, GNM green, ours blue',(20,1400),0,.8,(255,255,255),2)
cv2.imwrite(GD+'outline.png',np.hstack([res[V0][480:1000,200:880],res[V45][480:1000,60:740],res[V90][480:1000,40:720]]))
