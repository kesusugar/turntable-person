"""hair3.py : the shell with the video's hair, the unseen crown drawn along the flow, locks (cards) that take the shell's own colour -> r2\\parts\\Hair.npz, r2\\img\\Hair.png"""
import json,numpy as np,cv2
from ras import *; from scipy.ndimage import map_coordinates,gaussian_filter,zoom
B=json.load(open('r2.json'));K=B['cards'];ss=lambda q:np.clip(q,0,1);LU=np.float32([.11,.59,.3]);rs=np.random.RandomState(K.get('seed',5))
z=np.load('w2/shell.npz');SP,RS,RAD,c0,TM=z['SP'],z['rs'],z['rad'],z['c0'],float(z['TM']);sN=z['sN'].reshape(SP.shape);IM=np.load('w2/shell_rgba.npy');seen=np.load('w2/shell_seen.npy');H,W=seen.shape;NT,NP=RS.shape[0],RS.shape[1]-1
wt_,wp=np.radians(K['whorl']);wd=np.array([np.sin(wt_)*np.sin(wp),np.cos(wt_),np.sin(wt_)*np.cos(wp)])
def tp(D): return np.arccos(np.clip(D[...,1],-1,1)),np.arctan2(D[...,0],D[...,2])
def smp(A,D): t,p=tp(D);return map_coordinates(A,[np.clip(t/TM*(NT-1),0,NT-1),(p+np.pi)/2/np.pi*NP],order=1)
n3=rs.randn(9,9,9);n3=gaussian_filter(n3,.8);n3/=n3.std()
def flow(D,y):
    y=np.asarray(y)[...,None];away=D*(D@wd)[...,None]-wd;away/=np.linalg.norm(away,axis=-1,keepdims=True)+1e-6;Yv=np.array([0,1.,0]);dn=D*D[...,1:2]-Yv;dn/=np.linalg.norm(dn,axis=-1,keepdims=True)+1e-6;k=ss((K['down_y']-y)/55)*.88;d=away*(1-k)+dn*k
    side=np.cross(D,d);w=map_coordinates(n3,[(D[...,i]+1)*4 for i in range(3)],order=1);d=d+side*(w*K['wave'])[...,None];return d/(np.linalg.norm(d,axis=-1,keepdims=True)+1e-6)
# --- crown out of the video's sight
h2,w2=H//2,W//2;gt=(np.arange(h2)+.5)/h2*TM;gp=(np.arange(w2)+.5)/w2*2*np.pi-np.pi;Tg,Pg=np.meshgrid(gt,gp,indexing='ij');D=np.stack([np.sin(Tg)*np.sin(Pg),np.cos(Tg),np.sin(Tg)*np.cos(Pg)],-1);rows=int(h2*.92);D=D[:rows]
fine=rs.randn(230,230,230).astype(np.float32);mass=gaussian_filter(rs.randn(48,48,48),.75).astype(np.float32);mass/=mass.std();f1=np.zeros(D.shape[:2],np.float32);f2=f1.copy();n=0
for sg in (1,-1):
    d=D.copy()
    for s in range(16):
        yv=c0[1]+d[...,1]*100;v=flow(d,yv);d=d+sg*v*.011;d/=np.linalg.norm(d,axis=-1,keepdims=True);f1+=map_coordinates(fine,[(d[...,i]+1)*114 for i in range(3)],order=1);f2+=map_coordinates(mass,[(d[...,i]+1)*23 for i in range(3)],order=1);n+=1
f1/=f1.std();f2/=f2.std();f1=cv2.resize(f1,(W,rows*2));f2=cv2.resize(f2,(W,rows*2))
rgb,al=IM[...,:3].copy(),IM[...,3].copy();py=z['pos'][...,1];pz=z['pos'][...,2];py=py-11*ss((abs(z['pos'][...,0])-32)/20);nq=ss((-40-py)/14)*(pz<-20);al=al**(1+.9*nq)*(1-nq*(1-ss((py+80)/20)**.9*(.55+.45*ss((py+60+9*np.interp(np.arange(W)%W,np.arange(0,W,14),rs.randn(len(np.arange(0,W,14))))[None])/12))));sk=cv2.erode(np.uint8(seen),np.ones((31,31)))
sf=cv2.GaussianBlur(np.float32(sk),(0,0),14);sf=np.where(sk>0,sf,0);sf=ss((sf-.5)*2)
def blur(a,s): return cv2.GaussianBlur(np.float32(np.concatenate([a[:,-400:],a,a[:,:400]],1)),(0,0),s)[:,400:-400]
b=blur(rgb*sk[...,None],90)/np.maximum(blur(sk,90),1e-4)[...,None];b=np.where((blur(sk,90)>1e-3)[...,None],b,np.float32([31,30,33]));b=.4*b+.6*np.float32([31,30,33])*K['crown'];r2=rows*2
syn=b[:r2]*np.exp(.42*f2+.16*f1-.05)[...,None];rgb[:r2]=rgb[:r2]*sf[:r2,:,None]+syn*(1-sf[:r2,:,None]);al[:r2]=np.where(sf[:r2]<1,np.maximum(al[:r2],np.where(np.arange(r2)[:,None]<h2*2*.35,1,al[:r2])),al[:r2])
gl=ss((f1-.7)/1.6)*cv2.erode(np.float32(al[:r2]>.95),np.ones((41,41)));rgb[:r2]*=(np.exp(K['crisp']*f1+.10*f2)+K['gloss']*gl)[...,None];l=(rgb@LU)[...,None];rgb=l+(rgb-l)*K['sat'];rgb=np.where(l<150,30*(np.maximum(l,2)/30)**K['contrast']*rgb/np.maximum(l,1),rgb)*np.float32(K['gain']);rgb=np.clip(rgb,3,255)
IM2=np.dstack([rgb,al]).astype(np.float32)
# --- locks
CW,CH=K['px'];MASKS=[]
for m in range(18):
    q=4;im=np.zeros((CH*2,CW*q),np.uint8);nc=rs.randint(2,4);cc=np.sort(rs.uniform(-.75,.75,nc));cl=rs.uniform(.80,1,nc);cl[rs.randint(nc)]=1
    for u in np.linspace(-.93,.93,34):
        i=np.argmin(abs(cc-u));e=cl[i]-abs(cc[i]-u)*.34-abs(rs.randn())*.07;s=np.linspace(0,e,24);pull=ss((s-.45)/.55)**1.6;x=u+(cc[i]-u)*pull*.80+.03*np.sin(s*5+rs.rand()*6);x*=1-.16*ss((.15-s)/.15)
        for a in range(23): cv2.line(im,(int((x[a]+1)/2*CW*q),int(s[a]*CH*2)),(int((x[a+1]+1)/2*CW*q),int(s[a+1]*CH*2)),255,max(2,int(14*(1-(s[a]/max(e,.1))**3)+2)),cv2.LINE_AA)
    a=cv2.resize(im,(CW,CH),interpolation=cv2.INTER_AREA).astype(np.float32)/255;a*=ss(np.linspace(0,1,CH)/.09)[:,None];MASKS.append(a)
FM=[]
for m in range(6):
    im=np.zeros((CH*2,CW*4),np.uint8)
    for j in range(rs.randint(2,5)):
        u=rs.uniform(-.6,.6);e=rs.uniform(.6,1);s=np.linspace(0,e,24);x=u*(1-.5*s)+.25*s**2*rs.randn()
        for a in range(23): cv2.line(im,(int((x[a]+1)/2*CW*4),int(s[a]*CH*2)),(int((x[a+1]+1)/2*CW*4),int(s[a+1]*CH*2)),255,max(2,int(16*(1-s[a]/e)+5)),cv2.LINE_AA)
    FM.append(cv2.resize(im,(CW,CH),interpolation=cv2.INTER_AREA).astype(np.float32)/255)
AH0=1536
def albd(D): t,p=tp(D);return map_coordinates(IM2[...,3],[np.clip(t/TM*H,0,H-1),np.clip((p+np.pi)/2/np.pi*W,0,W-1)],order=1)
def seeds(n,mind,ok):
    o=[];tr=0
    while len(o)<n and tr<n*300:
        tr+=1;d=rs.randn(3);d/=np.linalg.norm(d);r=float(smp(RS,d[None])[0]);p=c0+d*r
        if not ok(d,p): continue
        if o and min(np.linalg.norm(p-q[1]) for q in o)<mind*(1 if p[1]>-30 else .8): continue
        o.append((d,p))
    return o
PV,NV,UV,TV,cells=[],[],[],[],[];nv=0
def card(d,L,hw,lift,kind,mask,seg=6,flick=0.,swirl=0.,roll=0.):
    global nv
    D=[d];st=L/seg/4
    for i in range(seg*4): r=float(smp(RS,D[-1][None])[0]);v=flow(D[-1][None],[c0[1]+D[-1][1]*r])[0];v=v+np.cross(D[-1],v)*swirl*(i/seg/4);v/=np.linalg.norm(v);q=D[-1]+v*st/r;D.append(q/np.linalg.norm(q))
    D=np.array(D);s=np.linspace(0,1,seg*4+1);r=smp(RS,D);thick=ss((r-smp(RAD,D)-.6)/8);rr=r+lift(s)*thick+.25;C=c0+D*rr[:,None];tn=np.gradient(C,axis=0);tn/=np.linalg.norm(tn,axis=1,keepdims=True);n=np.stack([smp(sN[...,k],D) for k in range(3)],1);n-=tn*(n*tn).sum(1)[:,None];n/=np.linalg.norm(n,axis=1,keepdims=True);w=np.cross(tn,n);wr=w*np.cos(roll)+n*np.sin(roll)*thick[:,None]
    # colour from the shell under the card
    uu=np.linspace(-1,1,CW);si=np.linspace(0,seg*4,CH);f=lambda A:np.stack([np.interp(si,np.arange(seg*4+1),A[:,k]) for k in range(3)],1);Cs,ws=f(C),f(w);X=Cs[:,None]+ws[:,None]*(uu[None,:,None]*hw);q=X-c0;q/=np.linalg.norm(q,axis=2,keepdims=True);t,p=tp(q);px=cv2.remap(IM2,np.float32((p+np.pi)/2/np.pi*W-.5),np.float32(t/TM*H-.5),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    sv=np.linspace(0,1,CH)[:,None];sh=(K['ridge'][0]+K['ridge'][1]*(1-uu[None]**2))*(K['root']+(1-K['root'])*ss(sv/.3));st_=np.interp(uu,np.linspace(-1,1,20),rs.randn(20))*K['strand'];col=px[...,:3]*(sh*np.exp(st_)[None])[...,None]*np.exp(rs.randn()*K['vary']);a=mask*ss(px[...,3]*1.5-.1);cells.append(np.dstack([col,a*255]))
    j=np.arange(0,seg*4+1,4);tw=1-.35*ss((s[j]-.5)/.5);arch=hw*K['arch']
    cols=(-1,0,1) if kind=='L' else (-1,1)
    for u in cols: PV.append(C[j]+wr[j]*(u*hw)[None] if np.ndim(u*hw) else C[j]+wr[j]*(u*hw)+n[j]*(arch*(1-u*u)*thick[j])[:,None]);NN=n[j]+wr[j]*u*K['tilt'];NV.append(NN/np.linalg.norm(NN,axis=1,keepdims=True));UV.append(np.stack([np.full(seg+1,(u+1)/2*(CW-3)+1.5),s[j]*(CH-3)+1.5],1)+[0,0]);
    m=seg+1;b=nv;T=[]
    for c in range(len(cols)-1):
        i=np.arange(seg)+b+c*m;T+= [np.stack([i,i+1,i+m],1),np.stack([i+m,i+1,i+m+1],1)]
    TV.append(np.concatenate(T));nv+=m*len(cols)
wang=lambda d:np.degrees(np.arccos(np.clip(d@wd,-1,1)))
S1=seeds(K['n'],K['gap'],lambda d,p:p[1]>-62 and albd(d[None])[0]>.75 and wang(d)>7 and not (p[2]>62 and p[1]<60))
for d,p in sorted(S1,key=lambda q:q[1][1]):
    y=p[1];L=np.interp(y,[-78,-55,-20,20,60,100],[13,19,34,46,54,58])*rs.uniform(.8,1.2);hw=np.interp(y,[-75,-30,20],[4.,6.,8.])*rs.uniform(.7,1.3);up=rs.uniform(*K['up']);tip=rs.uniform(*K['tip']);side=ss((abs(p[0])-55)/15)*(p[2]>-20)*(y<50)
    if side: hw*=.75;L*=.8
    card(d,L,hw,lambda s,u=up,t=tip:-.6+(u+.6)*ss(s/.55)**.8+(t-u)*ss((s-.6)/.4),'L',MASKS[rs.randint(18)],swirl=rs.randn()*.18,roll=rs.randn()*.10)
nlock=len(S1)
for x0,y0,L,hw in K['corner']:
    zf=np.sqrt(max(1-(x0/84)**2,.05))*84;d=np.array([x0,y0,zf])-c0;d/=np.linalg.norm(d);card(d,L,hw,lambda s:1.2+1.2*s-1.6*s**3,'L',MASKS[rs.randint(18)],swirl=-np.sign(x0)*.12);ce=cells[-1];uu=np.linspace(-1,1,CW);ce[...,:3]=np.float32([25,24,26])*np.exp(np.interp(uu,np.linspace(-1,1,16),rs.randn(16))*.16)[None,:,None];ce[...,3]=MASKS[rs.randint(18)]*255;nlock+=1
S2=seeds(K['fly'],9,lambda d,p:p[1]>5 and albd(d[None])[0]>.95 and wang(d)>10)
for d,p in S2:
    e=rs.uniform(2,6.);card(d,rs.uniform(24,42),2.4,lambda s,e=e:.4+e*s**1.7,'F',FM[rs.randint(6)],seg=5,swirl=rs.randn()*.7)
# --- shell mesh
ti=np.unique(np.linspace(0,NT-1,K['shell'][0]).round().astype(int));pi=np.unique(np.linspace(0,NP,K['shell'][1]+1).round().astype(int));Q=SP[np.ix_(ti,pi)];Nq=sN[np.ix_(ti,pi)];a,bq=len(ti),len(pi);i=(np.arange(a-1)[:,None]*bq+np.arange(bq-1)[None]).ravel();T=np.concatenate([np.stack([i,i+bq,i+1],1),np.stack([i+1,i+bq,i+bq+1],1)]);u=np.stack(np.meshgrid(pi/NP,ti/(NT-1)),-1).reshape(-1,2);am=cv2.dilate(al,np.ones((3,3)));cen=u[T];keep=np.zeros(len(T),bool)
for w_ in ([1,0,0],[0,1,0],[0,0,1],[.33,.34,.33],[.5,.5,0],[0,.5,.5],[.5,0,.5]): q=(cen*np.array(w_)[None,:,None]).sum(1);keep|=am[np.clip((q[:,1]*H).astype(int),0,H-1),np.clip((q[:,0]*W).astype(int),0,W-1)]>.06
T=T[keep];per=W//CW;nr=int(np.ceil(len(cells)/per));AH=AH0+nr*CH;atl=np.zeros((AH,W,4),np.float32);atl[:H]=IM2*[1,1,1,255];uv=[u*[W,H]]
for k,ce in enumerate(cells): y0,x0=AH0+k//per*CH,k%per*CW;atl[y0:y0+CH,x0:x0+CW]=ce
off=[];ci=0
for k,(ce) in enumerate(cells):
    ncol=3 if k<nlock else 2
    for _ in range(ncol): UV[ci]=UV[ci]+[k%per*CW,AH0+k//per*CH];ci+=1
uv=np.concatenate(uv+UV)/[W,AH];nS=a*bq;P=np.concatenate([Q.reshape(-1,3)]+PV);N=np.concatenate([Nq.reshape(-1,3)]+NV);T=np.concatenate([T]+[t+nS for t in TV]);us,inv=np.unique(T,return_inverse=True);P,N,uv,T=P[us],N[us],uv[us],inv.reshape(T.shape);fn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);bad=(fn*N[T].sum(1)).sum(1)<0;T[bad]=T[bad][:,[0,2,1]]
rgbA=atl[...,:3];m=np.float32(atl[...,3]>25);sm=cv2.GaussianBlur(rgbA*m[...,None],(0,0),3)/np.maximum(cv2.GaussianBlur(m,(0,0),3),1e-3)[...,None];atl[...,:3]=np.where((m>0)[...,None],rgbA,np.where((cv2.GaussianBlur(m,(0,0),3)>.01)[...,None],sm,[28,27,29]))
cv2.imwrite('r2/img/Hair.png',np.uint8(np.clip(atl,0,255)));hl=np.log(np.clip(atl[...,:3]@LU,8,90));hl=cv2.GaussianBlur(hl,(0,0),1.)-cv2.GaussianBlur(hl,(0,0),9);gx_=cv2.Sobel(hl,cv2.CV_32F,1,0,ksize=3)/8*K['bump'];gy_=cv2.Sobel(hl,cv2.CV_32F,0,1,ksize=3)/8*K['bump'];nn=np.dstack([-gx_,gy_,np.ones_like(hl)]);nn/=np.linalg.norm(nn,axis=2,keepdims=True);cv2.imwrite('r2/img/Hair_n.png',np.uint8((nn[...,::-1]*.5+.5)*255));np.savez('r2/parts/Hair.npz',P=((P+[0,1549.4829,0])/1000).astype(np.float32),N=N.astype(np.float32),uv=uv.astype(np.float32),T=T.astype(np.int32));print('locks',nlock,'fly',len(S2),'shell tris',int(keep.sum()),'all',len(T),'atlas',W,AH)
