"""crown.py : hair parted and swept to both sides, from the parting to the hem. One outer sheet a side whose columns ARE the way of the hair (u 0 hairline .. 1 middle of the back, v in mm from the parting), a darker inner one behind it; strands painted upright; the hairline dissolves in the sheet's front margin.
The person's numbers: WAY (azimuth, elevation as seen from CEN), PHI and PX (parting), BASE (colour, linear). Space: head mm."""
import numpy as np,cv2,json,os; from numba import njit; from scipy.ndimage import gaussian_filter,gaussian_filter1d as g1; from scipy.spatial import cKDTree; from scipy.interpolate import PchipInterpolator as PC
CEN=np.array([0,1555.,-5.]); SC=.96; sit=lambda p:SC*(p-[0,1549.48,0])/1000+[0,1.468,-.014]; unsit=lambda p:(p-[0,1.468,-.014])/SC*1000+[0,1549.48,0]; sm=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1)); unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
UU=(0,.25,.5,.75,1.); PHI=(56,29,4,-19,-40); PX=-.045          # root on the parting: degrees from straight up to the front
WAY=[((13,33.5),None,None,None,None),((25,32),(48,48),(84,55),(130,52),(184,37)),((36,25),(58,37),(90,42),(131,40),(184,28)),((45,15),(66,26),(94,29),(132,27),(184,17)),((45,3),(73,6),(98,7),(134,5),(184,0)),((37,-14),(76,-14),(100,-14),(136,-14),(184,-13)),((40,-34),(76,-34),(102,-34),(137,-32),(184,-28)),((49,-50),(77,-50),(103,-50),(138,-48),(184,-46)),((56,-60),(78,-60),(104,-60),(138,-59),(184,-58)),((58,-69),(82,-69),(106,-69),(139,-68),(184,-67))]
MG=24.; SPAN=190.; W,H=1536,3072; KP=1.5; BASE=np.array([.080,.0465,.0355]); U0=MG/(MG+SPAN); SC_A=np.array([.215,.165,.140])
D=lambda a,e:np.array([np.sin(np.radians(a))*np.cos(np.radians(e)),np.sin(np.radians(e)),np.cos(np.radians(a))*np.cos(np.radians(e))])
def clumps(seed):          # locks 8-20 mm wide: borders in u, light of each
    r=np.random.RandomState(seed); b=[-.02]
    while b[-1]<1.02: b.append(b[-1]+r.uniform(8,20)/SPAN)
    b=np.array(b); return b,np.exp(r.normal(0,.20,len(b))),r.uniform(-.5,.5,len(b))
def inlock(u,c): b,l,p=c; k=np.clip(np.searchsorted(b,u)-1,0,len(b)-2); x=(u-b[k])/(b[k+1]-b[k]); return 1-(2*x-1)**2,l[k],p[k]
PSI=lambda u,mm,ph=0:2*np.pi*(mm-112)/(118+16*np.sin(u*11))+1.5*np.sin(u*6.5)+ph          # the wave: crest at 0
WV=lambda u,mm:sm(mm,70,135)*(1-.45*sm(u,.45,.9))
def grid(nu=52,nv=58):
    q=[]; r=np.array([[PX,np.cos(np.radians(p)),np.sin(np.radians(p))] for p in PHI]); q.append(r)
    for row in WAY: q.append(np.array([D(*c) if c else [np.nan]*3 for c in row]))
    for k in range(5):
        if np.isnan(q[1][k,0]): q[1][k]=unit(q[0][k]*.5+q[2][k]*.5)
    q=unit(np.array(q)); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q.mean(1),axis=0),axis=1))]; s/=s[-1]; v=np.linspace(0,1,nv)**.88; g=PC(s,q,axis=0)(v); u=np.linspace(0,1,nu); g=unit(PC(UU,g.transpose(1,0,2),axis=0)(u)).transpose(1,0,2); g0=g[0].copy(); g=unit(gaussian_filter(g,(1.,.8,0),mode='nearest')); g[0]=g0; g[1]=unit(g[0]+g[2])
    n0=5; ed=g[:,0]; t=unit(np.gradient(ed,axis=0)); out=unit(np.cross(ed,t)); out*=np.sign((out*(g[:,0]-g[:,4])).sum(1,keepdims=True)); m=[unit(ed+out*(MG/105.)*(1-k/n0)*np.minimum(1,np.linspace(0,1,nv)[:,None]/.05+.15)) for k in range(n0)]; return np.concatenate([np.stack(m,1),g],1),np.r_[np.linspace(0,U0,n0+1)[:-1],U0+(1-U0)*u],v
def cloud(P,T): return np.concatenate([P,P[T].mean(1),(P[T[:,0]]+P[T[:,1]])/2,(P[T[:,1]]+P[T[:,2]])/2,(P[T[:,2]]+P[T[:,0]])/2])
def radius(G,hair):
    f=np.load('../gnm14/m/parts/Face_Portrait.npz'); c=np.load('../gnm14/cap.npz'); cp=c['P'].astype(float); cp=cp if cp[:,1].min()>1000 else cp+[0,1549.48,0]; Sk=np.concatenate([cloud(f['P']*1000.,f['T']),cloud(cp-0,c['T'])])-CEN; Ha=cloud(unsit(hair['P']),hair['T'])-CEN
    def q_(X,deg,pc):
        r=np.linalg.norm(X,axis=1); ok=r>45; X,r=X[ok],r[ok]; k=cKDTree(X/r[:,None]).query_ball_point(G.reshape(-1,3),2*np.sin(np.radians(deg)/2)); return np.array([np.percentile(r[i],pc) if len(i)>2 else np.nan for i in k]).reshape(G.shape[:2])
    sk=q_(Sk,2.2,94); ha=q_(Ha,7,82); sk=np.where(np.isnan(sk),np.nanmedian(sk),sk); ha=np.where(np.isnan(ha),sk+8,ha); return sk,np.maximum(ha,sk+5)
@njit(cache=True)
def paint(img,pts,col,al,wd,mx,my):
    H,W=img.shape[0],img.shape[1]; best=np.zeros((H,W),np.float32); hold=np.zeros((H,W,3),np.float32); aa=.5*(mx+my)*.75
    for s in range(pts.shape[0]):
        x0,x1,y0,y1=W,-1,H,-1
        for k in range(pts.shape[1]-1):
            if al[s,k]<=.002 and al[s,k+1]<=.002: continue
            ax,ay,bx,by=pts[s,k,0],pts[s,k,1],pts[s,k+1,0],pts[s,k+1,1]; g=max(wd[s,k],wd[s,k+1])*.5+aa; u0,u1=int(max(0,min(ax,bx)-g/mx)),int(min(W-1,max(ax,bx)+g/mx+1)); v0,v1=int(max(0,min(ay,by)-g/my)),int(min(H-1,max(ay,by)+g/my+1)); dx,dy=(bx-ax)*mx,(by-ay)*my; L=dx*dx+dy*dy+1e-9
            for y in range(v0,v1+1):
                for x in range(u0,u1+1):
                    px,py=(x+.5-ax)*mx,(y+.5-ay)*my; t=min(1.,max(0.,(px*dx+py*dy)/L)); d=np.sqrt((px-t*dx)**2+(py-t*dy)**2); w=(wd[s,k]*(1-t)+wd[s,k+1]*t)*.5; q=min(1.,max(0.,(w+aa-d)/(2*aa)))*min(1.,2*w/(2*aa)+.25)*(al[s,k]*(1-t)+al[s,k+1]*t)
                    if q>best[y,x]:
                        best[y,x]=q
                        for i in range(3): hold[y,x,i]=col[s,k,i]*(1-t)+col[s,k+1,i]*t
            x0,x1,y0,y1=min(x0,u0),max(x1,u1),min(y0,v0),max(y1,v1)
        for y in range(y0,y1+1):
            for x in range(x0,x1+1):
                q=best[y,x]
                if q>0:
                    for i in range(3): img[y,x,i]=img[y,x,i]*(1-q)+hold[y,x,i]*q
                    img[y,x,3]=img[y,x,3]*(1-q)+q; best[y,x]=0
M=44; tt=np.linspace(0,1,M)
def picture(rs,cl,LEN):
    MX,MY=(MG+SPAN)/W,LEN/H; im=np.zeros((H,W,4),np.float32); Y,X=np.mgrid[:H,:W]; u=((X+.5)/W-U0)/(1-U0); mm=(Y+.5)*MY; no=lambda sx,sy:(lambda n:n/n.std())(cv2.GaussianBlur(np.float32(rs.randn(H,W)),(0,0),sigmaX=sx*KP,sigmaY=sy*KP)); lock=no(7,170); hem=LEN-28; SH=lambda q:58.*sm(q,.10,.26)*(1-sm(q,.72,.90))          # (shorter where it meets the shoulder)
    hl=150.          # mm along the front edge where the hairline ends (before the ear)
    root=.60*sm(u+.012*no(16,30),-.055,.045)*(1-sm(mm,hl-25,hl+20)); im[...,:3]=np.array([.045,.027,.021])*root[...,None]; im[...,3]=root          # the roots' shadow on the skin
    a=sm(u+.012*no(9,16)*(1-sm(mm,hl,hl+30)),.045,.125)*(1-sm(mm,hl-20,hl+25))+sm(u+.012*no(7,110),.008,.040)*sm(mm,hl-20,hl+25); a=a*(1-sm(mm+SH(u)+9*no(9,60),hem-92,hem-52)); im[...,:3]=im[...,:3]*(1-a[...,None])+(BASE*(.40+.32*sm(mm+SH(u),hem-190,hem-110))[...,None])*a[...,None]; im[...,3]=1-(1-im[...,3])*(1-a)
    def gloss(uu,m,p): c=np.cos(PSI(uu,m)+rs.normal(0,.55)); j1,j2,a1,a2=rs.normal(0,9),rs.normal(0,14),rs.gamma(1.6,.36),rs.gamma(1.4,.36); return .66+a1*np.exp(-((m-46-9*np.sin(uu*7)-j1)/9)**2)+.5*a2*np.exp(-((m-92-j2)/13)**2)+a2*WV(uu,m)*np.clip(c,0,1)**4-.16*WV(uu,m)*np.clip(-c,0,1)-.40*np.exp(-(m/13)**2)
    wd_=np.clip(.9+1.5*no(7,60),.0,3.4)*(1-sm(u,.06,.24))*sm(u,-.03,.02)+np.clip(.12+.32*no(6,60),0,.8)*(1-sm(u,.22,.62)); pt=(1-sm(mm+.5*no(5,5),wd_*.55,wd_*1.15+.15))*.72; im[...,:3]=im[...,:3]*(1-pt[...,None])+np.array([.215,.128,.098])*pt[...,None]; im[...,3]=np.maximum(im[...,3],pt)
    P_,C_,A_,D_=[],[],[],[]; hb=[-.03]
    while hb[-1]<1.05: hb.append(hb[-1]+rs.uniform(3,6)/SPAN)
    hb=np.array(hb); he=hem-rs.uniform(0,66,len(hb))*rs.choice([.25,1.],len(hb))-SH(hb); hd=rs.normal(0,.006,len(hb))
    def one(uu,m,w,al,b,wild=False):
        p,l,_=inlock(uu,cl); n=lock[np.clip((m/MY).astype(int),0,H-1),np.clip(((U0+uu*(1-U0))*W).astype(int),0,W-1)]; g=.62 if wild else gloss(uu,m,p)*(.70+.42*p)*l*np.exp(.16*n)*(.66+.34*sm(uu,0,.05)); P_.append(np.stack([(U0+uu*(1-U0))*W,m/MY],1)); C_.append(BASE*(b*g)[:,None]*(1+rs.normal(0,.05)*np.array([1,0,-1])) if not np.isscalar(b*g) else np.tile(BASE*b*g,(M,1))); A_.append(al); D_.append(w)
    w_=lambda:rs.uniform(.17,.30)
    def sway(uu,m): return .006*WV(uu,m)*np.sin(PSI(uu,m)+1.)
    for i in range(8200):          # the mass: from the parting to the hem; near the hem every strand belongs to a pointed lock
        u0=rs.uniform(0,1.02); lng=rs.rand()<.70; s0=(-3 if rs.rand()<.50+.45*sm(u0,.08,.28) else rs.gamma(1.5,3.2)) if rs.rand()<.55 else rs.uniform(8,200); k=np.clip(np.searchsorted(hb,u0)-1,0,len(hb)-2); uc=(hb[k]+hb[k+1])/2; end=(he[k]+rs.uniform(-14,4)) if lng else min(s0+rs.uniform(60,170),he[k]); s0=min(s0,end-40); m=s0+(end-s0)*tt; uu=u0+rs.normal(0,.008)*np.sin(tt*3+rs.uniform(0,6)); c=sm(m,he[k]-80,he[k]+2); uu=uc+(uu-uc)*(1-.90*c)+hd[k]*c+sway(u0,m)+rs.normal(0,.028)*np.exp(-np.maximum(m,0)/7); hi=2.1 if rs.rand()<.06 else 1.
        one(uu,m,w_()*(1-.55*tt**4)*(.55+.45*sm(m,0,16)),sm(tt,-.02,.05)*(1-sm(tt,.90 if lng else .7,1.))*rs.uniform(.7,1.),np.full(M,np.exp(rs.normal(0,.30))*hi*(1 if i>2300 else .62)))
    for i in range(3000):          # out of the hairline, up and back into the mass: thin at its edge, dense 10 mm further in
        m0=rs.uniform(-2,hl); l=rs.uniform(35,130); m=np.maximum(m0+l*tt,0); st=.055-.100*rs.rand()**1.6; k=rs.uniform(.03,.17); uu=st+k*(1-(1-tt)**1.7); one(uu,m,w_()*(.62+.38*sm(tt,0,.3))*(1-.5*tt**2),sm(tt,-.03,.16)*(1-sm(tt,.6,1.))*rs.uniform(.55,1.),np.full(M,np.exp(rs.normal(0,.25))*.95))
    for g in range(430):          # baby hairs in tufts: most are rooted on the skin and run back into the hair, some bow outward; dense by the parting, thinner to the temples
        m0=rs.uniform(0,1)**1.35*(hl+6); far=rs.rand()**1.5; back=rs.rand()<.68; an=rs.normal(.95 if back else -.45,.42)*(1. if m0>14 else rs.choice([.5,1.4])); cv=rs.normal(-.7 if back else .9,.5); L_=rs.uniform(6,15)*(1-.25*far)
        for i in range(rs.randint(5,12)):
            st=.034-(.088 if back else .040)*far+rs.normal(0,.006); l=L_*rs.uniform(.6,1.25); th=an+rs.normal(0,.16)+(cv+rs.normal(0,.25))*tt; one(st+np.cumsum(np.sin(th))/M*l/SPAN,np.maximum(m0+rs.normal(0,1.6)+np.cumsum(np.cos(th))/M*l,0),rs.uniform(.17,.30)*(1-.72*tt),sm(tt,-.1,.18)*(1-sm(tt,.5,1.))*rs.uniform(.45,1.)*(1-.40*far),.8*np.exp(rs.normal(0,.2)),True)
    for g in range(20):           # thin strands that fall before temple and cheek and cover the face's edge
        r2=np.random.RandomState(900+g+int(cl[0][1]*1e4)%70); m0=r2.uniform(72,120); l=r2.uniform(85,150); o0=-r2.uniform(.004,.058); ph_=r2.uniform(0,6.3)
        for i in range(r2.randint(4,10)): m=m0+rs.normal(0,5)+l*rs.uniform(.75,1.1)*tt; uu=.022+(o0-.022+rs.normal(0,.0035))*sm(tt,0,.30)+.005*np.sin(tt*5+ph_)*tt+.012*sm(tt,.6,1.); one(uu,m,rs.uniform(.17,.27)*(1-.7*tt**2),sm(tt,-.05,.10)*(1-sm(tt,.62,1.))*rs.uniform(.6,1.),rs.uniform(.7,1.1),True)
    for i in range(140):            # wisps before the ear
        g=i//7; r2=np.random.RandomState(100+g+int(cl[0][1]*1e4)%50); m0=100+60*r2.rand(); l=r2.uniform(28,75); uu=.018+rs.normal(0,.005)-r2.uniform(.02,.06)*np.sin(tt*r2.uniform(1.6,3.))+.007*np.sin(tt*7+g); one(uu,m0+l*tt*rs.uniform(.75,1.1),.18*(1-.75*tt**2),sm(tt,-.05,.12)*(1-sm(tt,.6,1.))*rs.uniform(.6,1.),1.,True)
    for i in range(150):          # loose strands over the front edge, from the cheek to the hem
        g=i//9; r2=np.random.RandomState(300+g); m0=150+170*r2.rand(); l=r2.uniform(50,120); uu=.02+rs.normal(0,.006)-r2.uniform(.02,.055)*np.sin(tt*r2.uniform(1.5,2.9))+.008*np.sin(tt*6+g); one(uu,np.minimum(m0+l*tt*rs.uniform(.8,1.1),hem-10),.20*(1-.7*tt**2),sm(tt,-.05,.12)*(1-sm(tt,.6,1.))*rs.uniform(.6,1.),rs.uniform(.8,1.5),True)
    for i in range(500):          # the temples: more of them, longer, combed back and down in small bows
        m0=rs.uniform(62,hl+14); g=int(m0/7); r2=np.random.RandomState(700+g); far=rs.rand()**1.3; st=.026-.066*far+.006*r2.normal(); l=rs.uniform(9,26); an=r2.normal(.25,.45)+rs.normal(0,.3); cv=r2.normal(-.2,.8)+rs.normal(0,.3); th=an+cv*tt; one(st-np.cumsum(np.sin(th))/M*l/SPAN,m0+np.cumsum(np.cos(th))/M*l,rs.uniform(.18,.30)*(1-.72*tt),sm(tt,-.12,.15)*(1-sm(tt,.45,1.))*rs.uniform(.5,1.)*(1-.35*far),np.exp(rs.normal(0,.2)),True)
    for i in range(420):          # single fine strands that catch the light, on top
        u0=rs.uniform(.03,1.); s0=rs.uniform(0,230); m=s0+rs.uniform(60,150)*tt; uu=u0+rs.normal(0,.012)*tt+sway(u0,m); one(uu,np.minimum(m,hem-60),.16*(1-.4*tt),sm(tt,0,.2)*(1-sm(tt,.75,1.))*rs.uniform(.45,.85),np.full(M,rs.uniform(1.7,2.7)))
    for i in range(5): one(U0*0-U0/(1-U0)+(.10+.035*i+.02*np.sin(tt*4+i*1.3))*U0/(1-U0),LEN*(.80+.17*tt),.30*(1-.7*tt**2),sm(tt,0,.15)*(1-sm(tt,.6,1.))*0.85,1.25,True)          # (the strip the flying hairs use)
    paint(im,np.array(P_,np.float32),np.array(C_,np.float32),np.array(A_,np.float32),np.array(D_,np.float32),MX,MY)
    return im          # the scalp's line at the parting
def clear(X,G,MM,UR):          # brought forward before cheek and jaw: where the front edge dipped behind the skin it left a notch in the cheek's outline
    from ras import raster; from scipy.ndimage import maximum_filter,map_coordinates
    f=np.load(G+'face.npz'); p=unsit(f['P'].astype(float)); Z=raster(np.stack([p[:,0]+100,1640-p[:,1],p[:,2]],1),f['T'].astype(np.int64),220,201,False)[2]; Z=np.where(Z<-100,-100,Z); Z=maximum_filter(Z,(5,3)); z=map_coordinates(Z,[(1640-X[...,1]).ravel(),(X[...,0]+100).ravel()],order=1,mode='nearest').reshape(MM.shape)
    on=sm(MM,70,100)*(1-sm(UR,.16,.40))*(X[...,1]>1440); d=np.clip(z+2.2-X[...,2],0,26)*on; d=np.where(z<-60,0,d); d=np.maximum(d,gaussian_filter(np.maximum(d,gaussian_filter(d,(2,1.5))),(2.,1.5))); print('front edge forward by up to %.0f mm'%d.max()); X=X.copy(); X[...,2]+=d; return X
def shirt(P,G):          # out of the shirt; what lies on it moves with it
    c=dict(np.load(G+'clothes.npz')); k=np.flatnonzero((c['P'][:,1]>1.15)&(abs(c['P'][:,0])<.23)); cp,cn=c['P'][k].astype(float),unit(c['N'][k].astype(float)); t=cKDTree(cp); B=sit(P)
    for _ in range(4): dd,i=t.query(B,k=6); n=unit(cn[i].mean(1)); h=((B-cp[i].mean(1))*n).sum(1); near=(B[:,1]<1.37)&(dd[:,0]<.055); B=B+n*np.where(near,np.clip(.0075-h,0,.045),0)[:,None]
    return B,t.query(B),c,k
def make(V,G,seed=11):
    hair=dict(np.load(G+'hair.npz')); names=json.load(open(G+'../model.json'))['order']; ps=[]; tx=[]
    for s,sg in enumerate((-1,1)):
        g,uu,v0=grid(); ur=(uu-U0)/(1-U0); UR=np.tile(ur,(len(v0),1)); cl=clumps(seed+s); d=g.copy(); d[...,0]*=sg
        if sg<0: d[...,0]+=2*PX*np.exp(-(v0/.05)**2)[:,None]; d=unit(d)          # both halves meet on the one parting
        d[...,0]+=((.011*np.sin(ur*21+.6)+.006*np.sin(ur*47))*sm(ur,0,.06))[None]*np.exp(-(v0/.05)**2)[:,None]; d=unit(d)          # the parting wanders a little
        sk,ha=radius(d,hair); ha=gaussian_filter(ha,(2.4,3.2),mode='nearest'); el=np.degrees(np.arcsin(d[...,1])); mm=np.r_[0,np.cumsum(np.linalg.norm(np.diff(d*np.median(ha)*1.,axis=0),axis=2).mean(1))]; MM=np.repeat(mm[:,None],len(uu),1)
        hump=9.5*sm(MM,0,38)*(1-sm(MM,45,110))*sm(UR,0,.22); full=ha+2.+hump+3.5*sm(MM,110,150); full=sk+2.+(full-sk-2.)*sm(MM,-2,17); lo=.9+8.*sm(MM,120,160)*sm(UR,-.12,.03); r=sk+lo+(full-sk-lo)*sm(UR,-.01,.20)
        for j in range(len(uu)):          # below the ears the hair hangs: its distance from the axis kept
            i0=int(np.argmax(el[:,j]<-20)); hz=r[i0,j]*np.cos(np.radians(el[i0,j])); r[i0:,j]=hz*(1+.05*sm(-el[i0:,j],20,45)-.06*sm(-el[i0:,j],52,68))/np.cos(np.radians(el[i0:,j]))
        r=np.maximum(gaussian_filter(r,(1.,1.),mode='nearest'),np.where(el>-25,sk+.8,0)); X=CEN+d*r[...,None]
        for _ in range(2): mm=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X[:,5:],axis=0),axis=2).mean(1))]; MM=np.repeat(mm[:,None],len(uu),1)
        LEN=mm[-1]; print('length',round(LEN),'mm; hairline ends at',round(float(mm[np.argmax(el[:,5]<3)]))); hor=unit(X*[1,0,1]-CEN*[1,0,1]); wv=WV(UR,MM)*np.maximum(sm(UR,-.02,.06),sm(MM,165,215)); pr=inlock(UR,cl)[0]; sd=np.stack([hor[...,2],0*hor[...,0],-hor[...,0]],-1)*sg
        X=X+hor*((1.6*np.cos(PSI(UR,MM))*wv+2.0*(pr-.6)*sm(MM,25,70)*sm(UR,.03,.12)))[...,None]+sd*(1.4*np.sin(PSI(UR,MM)+.9)*wv*(1-sm(UR,.7,1.)))[...,None]
        X=clear(X,G,MM,UR); X=X+hor*(9.*sm(MM,LEN-120,LEN-15)**2*(1-.9*sm(UR,.08,.22)*(1-sm(UR,.75,.92))))[...,None]; n=unit(np.cross(np.gradient(X,axis=0),np.gradient(X,axis=1))); n*=np.sign((n*(d+hor)).sum(-1,keepdims=True)); kk=(1-sm(MM,0,26))[...,None]; n=unit(n*(.85-.6*kk)+unit(d+hor)*(.15+.6*kk)+[0,.10,0]); im=picture(np.random.RandomState(seed+s),cl,LEN); tx.append(im); I=np.arange(UR.size).reshape(UR.shape); mx=im[...,3]; vv=mm/LEN
        def tris(rows,cols,I):
            T=[]
            for i in rows:
                for j in cols:
                    if not(vv[i]>.76 and j<4) and mx[int(vv[i]*H):int(vv[i+1]*H)+1,int(uu[j]*W):int(uu[j+1]*W)+1].max()>.03: T+=[[I[i,j],I[i+1,j],I[i+1,j+1]],[I[i,j],I[i+1,j+1],I[i,j+1]]]
            return np.array(T)
        def part(X,n,T,uvu,vv_,c): P=X.reshape(-1,3); N=n.reshape(-1,3); f=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); T=np.where(((f*N[T].sum(1)).sum(1)<0)[:,None],T[:,::-1],T); ps.append(dict(P=P,N=N,uv=np.stack([uvu.ravel(),vv_.ravel()*.998+.001],1),T=T,C=np.full((len(P),3),c,np.float32)))
        VV=np.repeat(vv[:,None],len(uu),1); xa=(s+.002+.996*np.tile(uu,(len(vv),1)))/2; part(X,n,tris(range(len(vv)-1),range(len(uu)-1),I),xa,VV,1.)
        a_=np.argmax(mm>95); ii=np.r_[np.arange(a_,len(vv),2)]; jj=np.r_[np.arange(int(np.argmax(ur>.13)),len(uu),3),len(uu)-1]; Xi=X[ii][:,jj]-hor[ii][:,jj]*(17.*sm(mm[ii]-95,0,40)[:,None,None]+1)+sd[ii][:,jj]*0; ui=U0+(1-U0)*np.clip(1-ur[jj],.03,1); I2=np.arange(Xi.shape[0]*Xi.shape[1]).reshape(Xi.shape[:2]); T2=np.concatenate([np.stack([I2[:-1,:-1],I2[1:,:-1],I2[1:,1:]],-1).reshape(-1,3),np.stack([I2[:-1,:-1],I2[1:,1:],I2[:-1,1:]],-1).reshape(-1,3)]); part(Xi,unit(n[ii][:,jj]*.5+[0,.1,.6]),T2,(s+.002+.996*np.tile(ui,(len(ii),1)))/2,np.repeat(np.minimum(vv[ii]*1.02,1)[:,None],len(jj),1),.80)          # the inner layer, its picture turned round
        a_=np.argmax(mm>128); ii=np.arange(a_,len(vv),2); jj=np.r_[np.arange(12,len(uu),3),len(uu)-1]; Xc=X[ii][:,jj]-hor[ii][:,jj]*(26.*sm(mm[ii]-128,0,30)[:,None,None]+4); I3=np.arange(Xc.shape[0]*Xc.shape[1]).reshape(Xc.shape[:2]); T3=np.concatenate([np.stack([I3[:-1,:-1],I3[1:,:-1],I3[1:,1:]],-1).reshape(-1,3),np.stack([I3[:-1,:-1],I3[1:,1:],I3[:-1,1:]],-1).reshape(-1,3)]); part(Xc,unit(-hor[ii][:,jj]*.45+[0,.25,.8]),T3,(s+.002+.996*np.tile(uu[jj],(len(ii),1)))/2,np.repeat(vv[ii][:,None],len(jj),1),.92)          # the inside of the back hair, seen beside the neck
        rf=np.random.RandomState(50+s)
        for q in range(38):          # single hairs that stand off the outline
            j=int(np.clip(rf.normal(5+.36*(len(uu)-5),9),8,len(uu)-2)) if q<30 else rf.randint(9,len(uu)-1); m0=rf.uniform(15,230); l=rf.uniform(60,150); mq=np.linspace(m0,min(m0+l,LEN-5),9); j2=np.clip(j+rf.uniform(-3,3)*np.linspace(0,1,9),0,len(uu)-1.01); XX=np.array([[np.interp(jq,np.arange(len(uu)),[np.interp(mk,mm,X[:,c_,a]) for c_ in range(len(uu))]) for a in range(3)] for mk,jq in zip(mq,j2)]); o_=unit(XX-CEN-[0,-60,0]); XX=XX+o_*(np.sin(np.linspace(.0,2.7,9))*rf.uniform(3,8.5))[:,None]; td=unit(np.cross(np.gradient(XX,axis=0),o_)); S2=np.stack([XX-td*1.6,XX+td*1.6],1); IQ=np.arange(18).reshape(9,2); TQ=np.concatenate([np.stack([IQ[:-1,0],IQ[1:,0],IQ[1:,1]],-1),np.stack([IQ[:-1,0],IQ[1:,1],IQ[:-1,1]],-1)]); cu=np.array([.06,.30])*U0; part(S2,np.repeat(o_[:,None],2,1),TQ,(s+np.tile(cu,(9,1)))/2,np.repeat(np.linspace(.80,.97,9)[:,None],2,1),1.)
    for nme in ('hair','hair_far'):          # of the old hair only the cap and the dark curtain stay; the curtain is lit from the front, so no black hollow beside the neck
        q=dict(np.load(G+nme+'.npz')); b=(abs(q['uv']-[.34,.15])<.01).all(1); pp=unsit(q['P']); T=q['T'][b[q['T']].all(1)]; T=T[~((abs(q['C'][T][:,:,0].mean(1)-np.median(q['C'][(pp[:,1]<1560)&b][:,0]))<1e-3)&(pp[T][:,:,1].min(1)<1625)&(np.hypot(pp[T][:,:,0],pp[T][:,:,2]).max(1)>60)&(pp[T][:,:,1].min(1)<1600))]; k=np.unique(T); re=np.full(len(b),-1); re[k]=np.arange(len(k)); q={a:q[a][k] for a in q if a!='T'}; p=unsit(q['P']); low=(p[:,1]<1622)&(p[:,1]>1380); q['N']=np.where(low[:,None],unit(q['N']*.35+np.array([0,.25,.9])),q['N']).astype(np.float32); q['C']=np.where(low[:,None],.95,q['C']).astype(np.float32); np.savez(G+nme+'.npz',**q,T=re[T]); print(nme,len(T))
    cv2.imwrite(G+'hair_use.png',np.uint8(np.tile([[[48,54,72,255]]],(16,16,1)))); cv2.imwrite(G+'hair_n.jpg',np.full((16,16,3),(255,128,128),np.uint8)); cv2.imwrite(G+'hair_orm.jpg',np.full((16,16,3),(0,222,255),np.uint8))          # cap: one flat colour
    im=np.concatenate(tx,1); a=im[...,3]; s,k=im[...,:3].copy(),a.copy()
    for z in (1.5,5,16,60): b,h=cv2.GaussianBlur(im[...,:3],(0,0),z),cv2.GaussianBlur(a,(0,0),z); f=np.clip(1-k,0,1)*(h>1e-4); s+=b/np.maximum(h,1e-4)[...,None]*f[...,None]; k+=f
    s=s/np.maximum(k,1e-3)[...,None]; px=np.uint8(np.clip(np.dstack([s[...,::-1]**(1/2.2)*255,np.where(a>.975,1,a)*255])+.5,0,255)); px[...,:3]=(px[...,:3]+2)//4*4; px[...,3]=np.where(px[...,3]>=250,255,px[...,3]//8*8); cv2.imwrite(G+'fringe_use.png',px,[16,9]); cv2.imwrite(G+'fringe_orm.jpg',np.full((16,16,3),(0,222,255),np.uint8)); cv2.imwrite('tex_b.jpg',cv2.resize(np.uint8((px[...,:3]*a[...,None]*1.6+np.array([140,170,205])*(1-a[...,None])).clip(0,255)),(1024,1024),interpolation=cv2.INTER_AREA),[1,88])
    o=0; A={k:[] for k in ('P','N','uv','T','C')}
    for p in ps: [A[k].append(p[k]+(o if k=='T' else 0)) for k in A]; o+=len(p['P'])
    P,N,U,T,C=[np.concatenate(A[k]) for k in ('P','N','uv','T','C')]; u=np.unique(T); re=np.full(o,-1); re[u]=np.arange(len(u)); P,N,U,C,T=P[u],N[u],U[u],C[u],re[T]; y_=P[:,1]; B,(dd,i),c,kc=shirt(P,G); wn=.22*(1-sm(y_,1345,1425)); wu=.20*(1-sm(y_,1325,1395)); F=np.zeros((len(P),len(names))); F[:,names.index('Head')]=1-wn-wu; F[:,names.index('Neck')]=wn; F[:,names.index('UpperChest')]=wu; Fc=np.zeros((len(c['P']),len(names))); np.add.at(Fc,(np.repeat(np.arange(len(Fc)),4),c['J'].astype(int).ravel()),c['W'].astype(float).ravel()); m=((1-sm(B[:,1],1.262,1.352))*(.45+.45*(1-sm(dd,.012,.045))))[:,None]; F=F*(1-m)+Fc[kc][i]*m; j=np.argsort(-F,1)[:,:4]; w=np.take_along_axis(F,j,1); w=np.where(w<.01,0,w); w/=w.sum(1,keepdims=True)
    np.savez(G+'fringe.npz',P=B,N=N,uv=U,T=T,C=C,J=j,W=w.astype(np.float32)); print('crown',len(T),'triangles, picture',round(os.path.getsize(G+'fringe_use.png')/1e6,2),'MB')
