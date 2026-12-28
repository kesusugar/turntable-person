"""skin.py NAME : skin, roughness, pores, iris pictures on the repacked atlas"""
import sys
from gh import *; from atlas import *; HY,HF,BY,BB=[PJ['hairline'][k] for k in ('y','front','ear_y','back')]; os.makedirs(D+'/m/img',exist_ok=True)
def pushpull(a,w):
    """holes (w 0) filled smoothly from their surroundings"""
    a=np.float32(a); w=np.float32(w); 
    if min(w.shape)<=4: s=w.sum(); return np.where(w[...,None]>0,a,(a*w[...,None]).sum((0,1))/max(s,1e-6)).astype(np.float32)
    h,b=(w.shape[0]+1)//2,(w.shape[1]+1)//2; aw=cv2.resize(a*w[...,None],(b,h),interpolation=cv2.INTER_AREA); ww=cv2.resize(w,(b,h),interpolation=cv2.INTER_AREA); lo=pushpull(aw/np.maximum(ww,1e-6)[...,None]*(ww>0)[...,None],np.minimum(ww*2,1)); return a*w[...,None]+cv2.resize(lo,(w.shape[1],w.shape[0]),interpolation=cv2.INTER_LINEAR)*(1-w[...,None])
H=BASE; IM=D+'/m/img/'; N_=2048; M=G(); z=np.load(D+'/shape.npz'); P=z['P']; sk=M.tile==1001; T3=M.T[sk]; uvc=M.z['uv'][sk]; gb=lambda x,s:cv2.GaussianBlur(np.float32(x),(0,0),s)
k=np.c_[T3.reshape(-1),np.round(uvc.reshape(-1,2)*1e5)].astype(np.int64); u,i,inv=np.unique(k,axis=0,return_index=True,return_inverse=True); vi=u[:,0]; T=inv.reshape(-1,3); uv=atlas(uvc.reshape(-1,2)[i]); full=normals(P,T3); Pv,Nv=P[vi],full[vi]
I,B,_=raster(np.c_[uv*N_-.5,np.zeros(len(uv))],T,N_,N_,False); m=I>=0; att=lambda A:inter(np.asarray(A,float).reshape(len(vi),-1),T,I,B); pos=att(Pv); nor=att(Nv); nor/=np.linalg.norm(nor,axis=2,keepdims=True)+1e-9; mask=lambda n:att(M.g(n)[vi])[...,0]
x,y,zz=pos[...,0],pos[...,1],pos[...,2]; ax=abs(x)
def lab(i): return cv2.cvtColor(np.float32(i)/255,cv2.COLOR_BGR2LAB)
def bgr(l): return cv2.cvtColor(np.float32(l),cv2.COLOR_LAB2BGR)*255
im=lambda n:cv2.imread(H+'img/'+n); src=[]
for n,f in (('Face_Portrait','Face_Portrait_7.png'),('Skin_Neck','Skin_Neck_7.png')): a=np.load(H+'parts/%s.npz'%n); src.append((a['P'].astype(float)*1000,a['T'].astype(np.int64),a['uv'].astype(float),im(f),a['N']))
# 1 front: hair13's cleaned video skin along the front camera's rays
c0=cam(V0); F=2; c2={**c0,'tx':c0['tx']*F+.5,'ty':c0['ty']*F+.5,'s':c0['s']*F}; p,t,w,ii,_=src[0]; Io,Bo,Zo=raster(project(p,c2),t,2880,2160,False); plate=tex(ii,inter(w,t,Io,Bo)).astype(np.float32); on=np.float32(Io>=0); plate=pushpull(lab(plate),np.float32(on>0))
# the photograph itself (picture 0): brows, creases, lash lines, nostrils, lips untouched; only its broad tone follows hair13's cleaned skin (the hair's shade gone), strands over the forehead and temples taken from there
ph=lab(cv2.resize(pic(V0),(2160,2880),interpolation=cv2.INTER_LANCZOS4)); onf=np.float32(on>0); lo_=lambda i,s:np.stack([gb(i[...,c]*W3,s) for c in range(3)],-1)/(gb(W3,s)+1e-3)[...,None]
yy2,xx2=np.mgrid[0:2880,0:2160]/2.; px_=PJ['refit']['px']; brow=np.zeros((2880,2160),np.float32); eyeb=brow.copy()
for l in 'lr':
    a,b,c=[np.array(px_['brow_%s_%s'%(n,l)],float)*1.5 for n in ('in','mid','out')]; pp=np.polyfit([a[0],b[0],c[0]],[a[1],b[1],c[1]],2); u_=(xx2-a[0])/(c[0]-a[0]); brow=np.maximum(brow,(1-sm(abs(yy2-np.polyval(pp,xx2)),13,19))*sm(u_,-.12,.0)*(1-sm(u_,.84,.95))); ec=PJ['refit']['iris']['L' if l=='l' else 'R'][0]*1.5+(-1 if l=='l' else 2); eyeb=np.maximum(eyeb,1-sm(np.hypot((xx2-ec)/90,(yy2-556)/40),.85,1.1))
dk=gb(plate[...,0]-ph[...,0],1.2); W3=onf*(dk<9)*(1-brow)*(1-eyeb)*(yy2>380); tone=lo_(plate,46)-lo_(ph,46); ph2=ph+tone*np.float32([1.,1.,1.])
strand=np.float32((((dk>6)&(yy2<527))|((dk>1.5)&(yy2<552)&(abs(xx2-540)<78)))&(brow<.4)&(eyeb<.4)); strand=cv2.dilate(strand,np.ones((7,7))); usep=np.maximum(np.maximum(1-sm(yy2,468,492),strand*(yy2<600)),1-sm(xx2,318,345)*(1-sm(xx2,735,762)*(yy2<640))*1.) if 0 else np.maximum(np.maximum((1-sm(yy2,466,488))*(1-brow),strand),np.maximum(1-sm(xx2,300,330),sm(xx2,752,782))*(yy2<640)); usep=np.clip(gb(np.float32(usep),3)*(1-.0*brow),0,1)[...,None]; ph2=ph2*(1-usep)+plate*usep
g70=lambda i:gb(i,36); hb=np.maximum(ph2[...,0]-g70(ph2[...,0])-1.,0)*(yy2<760)*(abs(xx2-540)<75)*(1-eyeb); ph2[...,0]-=gb(hb,2)*.55; ph2[...,1]+=gb(hb,3)*.12; ph2[...,2]+=gb(hb,3)*.25; plate=np.float32(ph2)
q=project(pos[m],c2); Zg=raster(project(P,c2),T3,2880,2160,False)[2]; X=np.clip(np.round(q[:,0]).astype(int),0,2159); Y=np.clip(np.round(q[:,1]).astype(int),0,2879); vis=q[:,2]>Zg[Y,X]-1.; nz=(nor[m]@rot(c0).T)[:,2]
_n=len(q); _q=np.zeros((-(-_n//4096)*4096,2),np.float32); _q[:_n]=q[:,:2]; _q=_q.reshape(-1,4096,2); cf=cv2.remap(np.float32(plate),_q[...,0],_q[...,1],cv2.INTER_LINEAR).reshape(-1,3)[:_n]; a=np.zeros((N_,N_),np.float32); XX,YY=q[:,0]/F,q[:,1]/F; inner_=((np.abs(XX-540)<125)&(YY>600)&(YY<880))|((np.abs(XX-540)<222)&(YY>470)&(YY<=600)); a[m]=np.where(inner_,1.,np.clip((nz-.42)/.34,0,1))*vis*(cv2.erode(on,np.ones((9,9)))[Y,X]>0)
front=np.zeros((N_,N_,3),np.float32); front[m]=cf
# 2 elsewhere: nearest places of hair13's skin, dark (hair) ones left out, smoothed over 3 mm
pts=np.concatenate([s[0] for s in src]); nn=np.concatenate([s[4] for s in src]); col=np.concatenate([lab(texl(s[3],s[2]).reshape(1,-1,3))[0] for s in src]); side=(abs(pts[:,0])>46)|(pts[:,1]<1490); clean=(col[:,0]>np.where(pts[:,1]<1490,45,63))&~((abs(pts[:,0])>44)&(pts[:,1]>1515)&(pts[:,2]<np.interp(pts[:,1],HY,HF)+5)); pts,nn,col=pts[clean],nn[clean],col[clean]
sub=(slice(None,None,4),slice(None,None,4)); mm=m[sub]; d,j=cKDTree(np.c_[pts,nn*12]).query(np.c_[pos[sub][mm],nor[sub][mm]*12],k=40,workers=3); wt=np.exp(-(d/3.5)**2/2)+1e-6/(1+d); near=np.zeros(mm.shape+(3,),np.float32); near[mm]=(col[j]*wt[...,None]).sum(1)/wt.sum(1)[:,None]; g_=np.zeros(mm.shape,np.float32); g_[mm]=np.exp(-(d[:,0]/9)**2)*(d[:,0]<14)
near=pushpull(near,g_*(~((ax[sub]>44)&(y[sub]>1512)&(zz[sub]<np.interp(y[sub],HY,HF)+4)))); near=np.stack([gb(near[...,c],2.) for c in range(3)],-1); near=cv2.resize(near,(N_,N_),interpolation=cv2.INTER_CUBIC)
# temple, scalp and ears: plain clean skin that goes on from the cheek
hl=(ax>44)&(y>1512)&(zz<np.interp(y,HY,HF)+7); a=a*(1-gb(np.float32(hl),6))*(1-mask('ears')); ai=np.zeros((N_,N_),np.float32); ai[m]=a[m]*inner_; a=np.minimum(gb(cv2.erode(a,np.ones((5,5))),6),1)*(a>0); a=np.maximum(a,gb(ai,1.2)*(ai>0)); L=near*(1-a[...,None])+front*a[...,None]
# 3 detail of the video's own 45 and 90 degree pictures on cheek and jaw (light and dark finer than 3 mm)
for kk in (V45,V90):
    c=cam(kk); pic_=lab(pic(kk)); dl=pic_[...,0]-gb(pic_[...,0],9); ok=np.float32(pic_[...,0]>58); ok=cv2.erode(ok,np.ones((9,9))); Z=raster(project(P,c),T3,1440,1080,False)[2]
    for sg in (1,-1):
        p_=pos[m]*[sg,1,1]; n_=nor[m]*[sg,1,1]; q=project(p_,c); Xi=np.clip(np.round(q[:,0]).astype(int),0,1079); Yi=np.clip(np.round(q[:,1]).astype(int),0,1439); f_=np.clip(((n_@rot(c).T)[:,2]-.5)/.3,0,1)*(q[:,2]>Z[Yi,Xi]-1.5)*ok[Yi,Xi]*(p_[:,1]<1535)*(p_[:,1]>1490); e=np.zeros((N_,N_),np.float32); e[m]=f_*np.clip(dl[Yi,Xi],-3,3); L[...,0]+=e*(1-a)*.7
# ears: hollows darker and redder, rims lighter
ear=mask('ears'); E=np.unique(np.sort(np.r_[T3[:,[0,1]],T3[:,[1,2]],T3[:,[2,0]]],1),axis=0); A=sp.coo_matrix((np.ones(2*len(E)),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),(len(P),len(P))).tocsr(); A=sp.diags(1/np.maximum(np.asarray(A.sum(1)).ravel(),1))@A; Q=P.copy(); [Q:=A@Q for _ in range(12)]; cv=((Q-P)*full).sum(1); cv=att(cv[vi])[...,0]
L[...,0]+=ear*np.clip(-cv*3.4,-19,2.5); L[...,1]+=ear*(1.+np.clip(cv,0,3)*.7); L[...,2]+=ear*np.clip(cv,0,3)*.8
# what the front camera cannot see round eyes, nose and mouth goes on from what it sees; inside the nostrils a plain dark red-brown
q=project(pos[m],c0); box=np.zeros((N_,N_),np.float32); box[m]=inner_*(pos[m][:,2]>50); sn=np.zeros((N_,N_),np.float32); sn[m]=vis*(nz>.0)*inner_; good=np.where(box>0,(cv2.erode(sn,np.ones((3,3)))>0),m).astype(np.float32); Lf=pushpull(L,good); w=gb(box*(good<.5),1.)[...,None]*(box>0)[...,None]; L=L*(1-w)+Lf*w
seen=np.zeros(m.sum(),bool)
for kk in (V0,V45,V90):
    c=cam(kk); Z_=raster(project(P,c),T3,1440,1080,False)[2]; Zm=raster(project(P*[-1,1,1],c),T3,1440,1080,False)[2]
    for sg,ZZ in ((1,Z_),(-1,Zm)): q2_=project(pos[m]*[sg,1,1],c); seen|=q2_[:,2]>ZZ[np.clip(q2_[:,1].astype(int),0,1439),np.clip(q2_[:,0].astype(int),0,1079)]-.8
hole=np.zeros((N_,N_),np.float32); hole[m]=(mask('nose_region')[m]>.5)*(~seen)*(q[:,1]>700)*(q[:,1]<758)*(abs(q[:,0]-540)<62); hole=gb(hole,2.5)[...,None]*.9; L=L*(1-hole)+np.float32([24,19,16])*hole
w=mask('mouth_sock')[...,None]; L=L*(1-w)+np.float32([30,30,17])*w
# 4 the hairline: short hairs drawn from it backwards over clean skin
R_=12; y0,y1,z0,z1=1500,1680,-110,85; rs=np.random.RandomState(3); cov=np.zeros((int((y1-y0)*R_),int((z1-z0)*R_)),np.float32)
def inside(yy,zv,e=0.): return (zv<np.interp(yy,HY,HF)-e)&((yy>1568)|(zv>np.interp(yy,BY,BB)+e))
yy=rs.uniform(1516,1672,52000); zv=rs.uniform(-60,72,52000); ed=np.interp(yy,HY,HF)-zv+rs.normal(0,1.5,len(yy)); eb=np.where(yy>1568,30,zv-np.interp(yy,BY,BB))+rs.normal(0,.8,len(yy)); ok=(ed>0)&(eb>0)&(rs.rand(len(yy))<(.06+.94*sm(ed,0,12))*(.25+.75*sm(eb,0,3)))*(rs.rand(len(yy))<.12+.88*sm(yy,1518,1556))
for yv,z_ in zip(yy[ok],zv[ok]):
    l=rs.uniform(6,13)*(1. if yv>1555 else .75); s=sm(yv,1548,1580); a0=np.radians((1-s)*-80+s*(-24)+rs.normal(0,8)); t=np.linspace(0,1,7); an=a0+t*np.radians(rs.normal(-12,9)); Yp=yv+np.r_[0,np.cumsum(np.sin(an[1:])*l/6)]; Zp=z_-np.r_[0,np.cumsum(np.cos(an[1:])*l/6)]
    pl=np.stack([(Zp-z0)*R_,(y1-Yp)*R_],1); lay=np.int32(np.round(pl*16)); cv2.polylines(cov,[lay.reshape(-1,1,2)],False,1.,1,cv2.LINE_AA,4)
gy,gz=np.mgrid[0:cov.shape[0],0:cov.shape[1]]; gy=y1-(gy+.5)/R_; gz=(gz+.5)/R_+z0; dee=sm(np.interp(gy,HY,HF)-gz,5,20)*np.where(gy>1568,1,sm(gz-np.interp(gy,BY,BB),1,6))*sm(gy,1545,1570); cov=np.clip(gb(cov,1.1)*(.40+.50*sm(gy,1550,1572)),0,.86); cov=np.maximum(cov,gb(dee,6)*.93); soft=gb(cov,16)
smp=lambda q:cv2.remap(q,((zz-z0)*R_-.5).astype(np.float32),((y1-y)*R_-.5).astype(np.float32),cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderValue=0)
sd=sm(ax,34,50)*(1-ear)*m*(y>1500); h=smp(gb(cov,.5))*sd; s_=smp(soft)*sd; top=sm(y,1628,1650)*(1-sd*0)*m*(1-ear); top=np.maximum(top,sm(-zz,20,45)*sm(y,1500,1530)*m*(1-ear)); L[...,0]-=7*s_*(1-h); L[...,1]-=3*s_*(1-h); h=np.maximum(h,top)[...,None]; L=L*(1-h)+np.float32([16,8,9])*h
L=pushpull(L,np.float32(m)); o=np.uint8(np.clip(bgr(L)+.5,0,255)); cv2.imwrite(IM+'Face_Portrait_7.png',o)
# roughness and pores
ey=1549.5; rn=np.random.RandomState(4); nz_=lambda s:(lambda q:q/q.std())(gb(rn.randn(N_,N_),s)); lips=np.maximum(mask('upper_lip'),mask('lower_lip')); orb=np.maximum(mask('left_orbital_region'),mask('right_orbital_region')); Y0=y-ey; h=-np.maximum(nz_(.9)-1.,0)+.16*nz_(1.6)+.12*nz_(3.2); K=m*(1-lips)*(1-.8*orb)*(1-ear)*(.55+.45*np.exp(-((ax-20)/22)**2-((Y0+28)/24)**2)); n=np.zeros((N_,N_,3),np.float32)+[255,128,128]; n[...,2]-=30*K*cv2.Sobel(np.float32(h),5,1,0)/8; n[...,1]+=30*K*cv2.Sobel(np.float32(h),5,0,1)/8; cv2.imwrite(IM+'Face_Portrait_n.png',np.uint8(np.clip(n+.5,0,255)))
r=.62-.05*np.exp(-(ax/11)**2-((Y0+22)/34)**2)-.05*np.exp(-((ax-43)/14)**2-((Y0+22)/13)**2)-.05*np.exp(-(ax/30)**2-((Y0-40)/20)**2)-.24*lips+.02*nz_(2.); r=np.where(h[...]*0+np.maximum(top,smp(cov)*sd)>.4,.75,r); cv2.imwrite(IM+'Face_Portrait_r.png',np.uint8(np.clip(np.where(m,r,.5)*255,0,255)))
# eye pictures from the photograph: the disc is the angle from the eye's axis (100 degrees at the rim); iris made round and whole, whites smooth
ph0=lab(pic(V0)); R_=16.6; gy2,gx2=np.mgrid[0:512,0:512]; vx,vy=(gx2+.5)/256-1,-((gy2+.5)/256-1); th2=np.radians(100*np.hypot(vx,vy)); ph_=np.arctan2(vy,vx)
for s,l in (('L','R'),('R','L')):
    C=z['C'+s]; ic=np.array(PJ['refit']['iris'][l])*1.5; r1,i1=z['r%s1'%s],int(z['i'+s]); poly=project(P[r1],c0)[:,:2]; op=np.zeros((1440,1080),np.uint8); cv2.fillPoly(op,[np.int32(np.round(poly))],1); op=cv2.erode(op,np.ones((5,5)))
    ax_=np.array([(ic[0]-c0['tx'])/c0['s'],1549.4829-(ic[1]-c0['ty'])/c0['s'],0])-C; ax_[2]=np.sqrt(R_**2-ax_[0]**2-ax_[1]**2); axs=ax_/R_; e1=np.cross([0,1.,0],axs); e1/=np.linalg.norm(e1); e2=np.cross(axs,e1)
    d3=(np.sin(th2)*np.cos(ph_))[...,None]*e1+(np.sin(th2)*np.sin(ph_))[...,None]*e2+np.cos(th2)[...,None]*axs; q3=project((C+R_*d3).reshape(-1,3),c0).reshape(512,512,3); mx_,my_=q3[...,0].astype(np.float32),q3[...,1].astype(np.float32); pho=cv2.remap(ph0,mx_,my_,cv2.INTER_CUBIC); ok=(cv2.remap(op,mx_,my_,cv2.INTER_NEAREST)>0)&(np.degrees(th2)<82); rad=np.degrees(th2)
    ri=float(np.degrees(np.arcsin(41.5/2/c0['s']/R_))); hi=cv2.dilate(np.uint8((pho[...,0]>36)&(rad<ri*.75)),np.ones((13,13)))>0; good=ok&~hi; wh=ok&(rad>ri*1.16)
    # iris: what is seen, the hidden part from its mirror picture (up/down, left/right), then the mean of its ring
    A=np.where(good[...,None],pho,0); W4=np.float32(good); fl=[(A,W4*1.),(A[::-1],W4[::-1]*.02),(A[:,::-1],W4[:,::-1]*.01)]; iris=sum(a*w[...,None] for a,w in fl); ws=sum(w for _,w in fl); iris=iris/np.maximum(ws,1e-6)[...,None]; ring=np.zeros((512,512,3),np.float32); bn=np.clip((rad/1.).astype(int),0,99); sel_=good&(rad<ri*1.15)
    for b in range(int(ri*1.2)+1): k_=sel_&(bn==b); ring[bn==b]=np.median(pho[k_],0) if k_.any() else ring[bn==max(b-1,0)][:1]
    ring=np.stack([gb(ring[...,c],3) for c in range(3)],-1); iris=np.where((ws>1e-4)[...,None],.65*iris+.35*ring,ring); iris=np.stack([gb(iris[...,c],1.) for c in range(3)],-1)
    white=np.where(wh[...,None],pho,0); white=pushpull(white,np.float32(wh)); white=np.stack([gb(white[...,c],9) for c in range(3)],-1); cw=np.clip(gb(np.float32(wh),16)*5,0,1)[...,None]; white=white*cw+np.float32([76,5,4])*(1-cw); white[...,0]=np.clip(white[...,0]*1.04,0,90)
    k_=sm(rad,ri*.93,ri*1.13)[...,None]; o2=iris*(1-k_)+white*k_; hx,hy=(vx-.018)*256,(vy-.055)*256; o2[...,0]+=62*np.exp(-((hx/5.2)**2+(hy/5.2)**2)**1.5); cv2.imwrite(IM+'Face_Globe_%s.png'%s,np.uint8(np.clip(bgr(o2),0,255))); np.savez(D+'/eye_%s.npz'%s,C=C,frame=np.stack([e1,e2,axs])); print(s,'iris',round(ri,1),'deg, white L',white[...,0][wh].mean().round())
    # the lash card's picture: the photograph's own lashes above the rim, unrolled
    ui=z['r%s2'%s][:i1+1]; e=project(P[ui],c0)[:,:2]; f=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[ui],axis=0),axis=1))]; f/=f[-1]; uu=np.linspace(0,1,512); ex,ey_=[np.interp(uu,f,e[:,c]) for c in (0,1)]; vv=np.linspace(0,1,256)[:,None]; fan=(uu-.42)*(1 if s=='L' else -1)*6*vv; mx_=(ex[None]+fan).astype(np.float32); my_=(ey_[None]-vv*22).astype(np.float32); sl=cv2.remap(ph0[...,0],mx_,my_,cv2.INTER_CUBIC); bgk=cv2.morphologyEx(sl,cv2.MORPH_CLOSE,np.ones((3,31))); al=np.clip((np.maximum(gb(bgk,4)-sl,0)-3.5)/16,0,1); al=np.maximum(al,.5*(1-sm(vv,.02,.12))); al*=(1-sm(vv,.55,.98)*.85); lc=lc if s=='R' else np.zeros((256,1024,4),np.uint8); lc[...,:3]=(24,30,48); lc[:,(0 if s=='L' else 512):(512 if s=='L' else 1024),3]=np.uint8(255*np.clip(gb(al,.9),0,1)*.85)
cv2.imwrite(IM+'Face_Lashes.png',lc)
t_=cv2.resize(o,(1024,1024),interpolation=cv2.INTER_AREA); cv2.imwrite(D+'/skin.jpg',t_)
