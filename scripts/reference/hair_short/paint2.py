"""paint2.py : the video projected (one best picture a place) as hair colour + hair matte onto r2's head, neck and a hair shell -> r2\\img, w2\\shell.npz"""
import json,numpy as np,cv2,time
from ras import *; from scipy.ndimage import gaussian_filter,map_coordinates
EY=1549.4829;OFF=np.array([0,EY,0]);F=np.load('fit.npz');C={k:{**v,'at':np.array(v['at'])} for k,v in json.loads(str(F['cams'])).items()};LU=np.float32([.11,.59,.3]);ss=lambda q:np.clip(q,0,1)
B=json.load(open('r2.json'))
ld=lambda n:dict(np.load('r2/parts/%s.npz'%n));PN=['Face_Portrait','Skin_Neck','Face_Auricle_L','Face_Auricle_R'];G={n:ld(n) for n in PN};mm=lambda n:G[n]['P']*1000.-OFF
def blur(a,s): return cv2.GaussianBlur(a.astype(np.float32),(0,0),s)
def push(c,w,ss_=(2,5,12,30,70,160,400)):
    o=np.zeros_like(c,np.float32);t=np.zeros(c.shape[:2],bool);cw=c*w[...,None]
    for s in ss_: a=blur(cw,s);b=blur(w,s);k=~t&(b>(.15 if s<400 else 1e-5));o[k]=(a/np.maximum(b,1e-6)[...,None])[k];t|=k
    return o
class Pic:
    def __init__(s,k):
        s.k=k;s.c=C['h%03d'%k];s.y=(np.degrees(s.c['yaw'])+180)%360-180;im=cv2.imread('w2/f/h%03d.png'%k).astype(np.float32);s.im=im;H,W=im.shape[:2]
        l=im@LU;ch=im[...,2]-im[...,0];solid=np.float32((l>108)|((l>70)&(ch>48)));solid=np.float32(cv2.erode(solid,np.ones((3,3))));q=cv2.resize(im,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA);sw=cv2.resize(solid,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA);sw=np.where(sw>.95,1,0).astype(np.float32);pl=cv2.resize(push(q,sw,(1.5,3,7,16,40,120,400)),(W,H),interpolation=cv2.INTER_LINEAR)
        hc=np.float32([24,24,27]);d=pl-hc;a=((pl-im)*d).sum(2)/np.maximum((d*d).sum(2),300);a=ss((a-.10)/.72);s.a=a;s.hc=np.where(a[...,None]>.04,(im-(1-a[...,None])*pl)/np.maximum(a,.25)[...,None],hc);s.hc=np.clip(s.hc,8,130);lh=(s.hc@LU)[...,None];am=np.clip((a-.6)/.35,0,1)[...,None];lh=lh*(.8+.2*am)+0;s.hc=lh+(s.hc-(s.hc@LU)[...,None])*(.25+.75*am)*np.clip(12/np.maximum(np.ptp(s.hc,axis=2),1),0,1)[...,None]
        s.mark=np.zeros((H,W),np.float32);s.mark[10:80,15:260]=1
        s.occ={}
        for n in PN: s.occ[n]=raster(project(G[n]['P']*1000.,s.c),G[n]['T'].astype(np.int64),H,W,False)[2]
KS=B['pics'];t0=time.time();PIC=[Pic(k) for k in KS];print('pictures',len(PIC),round(time.time()-t0),'s')
def texels(P,T,uv,w,h,N): 
    I,Bc,_=raster(np.concatenate([uv*[w,h]-.5,np.zeros((len(uv),1))],1).astype(float),T.astype(np.int64),h,w,False);n=inter(N,T,I,Bc);n/=np.linalg.norm(n,axis=2,keepdims=True)+1e-9;return inter(P,T,I,Bc),n,I>=0
def gather(pos,nor,on,kind,power=10,prefer0=None,own=None,eps=3.):
    """best picture a texel; kind 'hair' -> freed hair colour + matte; 'skin' -> picture + matte"""
    h,w=on.shape;S_=np.zeros((h,w,4),np.float32);Wt=np.zeros((h,w),np.float32);best=np.zeros((h,w),np.float32)
    for p in PIC:
        c=p.c;eye=c['at']+rot(c).T@[0,0,c['D']]-OFF;q=project(pos.reshape(-1,3)+OFF,c).reshape(pos.shape);e=eye-pos;e/=np.linalg.norm(e,axis=2,keepdims=True);f=(nor*e).sum(2);X,Y=q[...,0].astype(np.float32),q[...,1].astype(np.float32);g=lambda a,m=cv2.INTER_LINEAR,b=0:cv2.remap(np.float32(a),X,Y,m,borderValue=b)
        v=on&(f>.1)&(X>4)&(X<1075)&(Y>4)&(Y<1435)&(g(p.mark)<.01)
        for n in PN:
            z=p.occ[n]
            if 'Auricle' in n and n!=own: z=cv2.dilate(z,np.ones((15,15)))
            v&=~(g(z,cv2.INTER_NEAREST,-1e9)>q[...,2]+eps)
        v=cv2.erode(np.uint8(v),np.ones((5,5)));fe=ss(cv2.distanceTransform(v,cv2.DIST_L2,3)/26);wt=ss((f-.1)/.9)*fe
        if prefer0 is not None: wt=wt*(1+prefer0*((.9 if p.k==0 else -.35)))
        wt=wt**power;src=p.hc if kind=='hair' else p.im
        col=np.dstack([cv2.remap(np.float32(src),X,Y,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)*GA[p.k],g(p.a)]);S_+=col*wt[...,None];Wt+=wt;best=np.maximum(best,ss((f-.1)/.9)*fe)
    return S_/np.maximum(Wt,1e-9)[...,None],best>.06
EDN=blur(np.random.RandomState(9).randn(1,4000),1.6)[0];EDN/=EDN.std()
def EDGE(y,z_):          # hair round the ear's top where no picture sees behind the ear: a ragged edge, not a line
    e=np.interp(z_,[-36,-26,-12,2,9,20,26],[-6,2,5,1,-6,-15,-9])+np.interp(z_*25+2000,np.arange(4000),EDN)*2.6;return ss((y-e)/5+.3)*ss((z_+37)/4)*ss((27-z_)/5)*(y<45)
GA={k:np.ones(3,np.float32) for k in KS}
# ---- skin
fi=cv2.imread('m/img/Face_Portrait.png').astype(np.float32);SZ=fi.shape[0];z=G['Face_Portrait'];P=mm('Face_Portrait');pos,nor,on=texels(P,z['T'],z['uv'],SZ,SZ,z['N']);x,y,zz=pos[...,0],pos[...,1],pos[...,2]
for p in PIC:          # every picture to the face's present tone
    q=project(pos[::4,::4].reshape(-1,3)+OFF,p.c);n4=SZ//4;X,Y=np.float32(q[:,0]).reshape(n4,n4),np.float32(q[:,1]).reshape(n4,n4);col=cv2.remap(p.im,X,Y,cv2.INTER_LINEAR).reshape(-1,3);a=cv2.remap(p.a,X,Y,cv2.INTER_LINEAR).ravel();Z=cv2.remap(p.occ['Face_Portrait'],X,Y,cv2.INTER_NEAREST).ravel()
    o=on[::4,::4].ravel()&(Z<q[:,2]+2)&(a<.05)&(y[::4,::4].ravel()<-12)&(y[::4,::4].ravel()>-80)&(abs(x[::4,::4].ravel())>30)
    if abs(p.y)>125: GA[p.k]=np.float32([1.1,1.08,1.06])
    elif o.sum()>400: GA[p.k]=np.float32(np.clip(np.median(fi[::4,::4].reshape(-1,3)[o]/np.maximum(col[o],20),0),.8,1.3))

ha,seenh=gather(pos,nor,on,'hair');sa=ha[...,3]
ax_=abs(x);side=ss((ax_-B['burn_x'])/6)*ss((B['burn_z']-zz)/6);reg=np.maximum(side*ss((y+62)/6),ss((-22-zz)/8)*ss((y+86)/4));reg*=1-ss((22-y)/6)*ss((zz-48)/6)
crown=ss((y-B['hairline'])/7)*ss((zz-20)/10)
deep=np.maximum(ss((-30-zz)/8)*ss((y+30)/20),ss((y-42)/8)*ss((22-zz)/8))
a=np.where(seenh,sa,0)*reg;a=np.maximum(a,EDGE(y,zz)*(ax_>45));a=np.maximum(a,np.maximum(crown,deep));hc=np.where(seenh[...,None],ha[...,:3],np.float32([22,21,23]))
SK=np.median(fi[on&(ax_>25)&(ax_<45)&(y<-15)&(y>-40)&(zz>30)],0)
# forehead: not a flat pink wash: the brow's own tone, cheek pores, a soft shade under the hair
fk=ss((y-24)/12)*ss((zz-5)/20);fine=fi-blur(fi,6);src=np.roll(fine,B.get('roll',0),0);rs=np.random.RandomState(4);nz=sum(blur(rs.randn(SZ,SZ),s)*s*w for s,w in ((1.2,.012),(2.6,.010),(22,.02),(60,.025)));tone=np.float32(B['forehead'])*SK;fh=tone*(1+nz[...,None]);shade=1-B['fringe_shade']*ss((y-38)/22)**1.2*(zz>0)
f2=fi*(1-fk[...,None]*.8)+fh*fk[...,None]*.8;f2=f2*shade[...,None]**np.float32([1.15,1.05,.85])
ub=(ss((-nor[...,1]-.3)/.4)*ss((-90-y)/8))[...,None];f2=f2*(1-ub)+np.float32(B['under'])*ub;out=f2*(1-a[...,None])+hc*a[...,None];cv2.imwrite('r2/img/Face_Portrait.png',np.uint8(np.clip(out,0,255)))
# ---- neck
z=G['Skin_Neck'];w,h=1536,1024;pos,nor,on=texels(mm('Skin_Neck'),z['T'],z['uv'],w,h,z['N']);c,seen=gather(pos,nor,on,'skin',6);c=c[...,:3];x,y,zz=pos[...,0],pos[...,1],pos[...,2];hn,sh=gather(pos,nor,on,'hair');an=np.where(sh,hn[...,3],0)
sk=seen&(c@LU>75)&(c[...,2]-c[...,0]>38)&(an<.04);sk=cv2.erode(np.uint8(sk),np.ones((9,9)))>0;base=push(np.where(sk[...,None],c,0),sk.astype(np.float32),(3,8,20,50,120,300));lo=blur(base,28);l=lo@LU;jaw=SK*np.float32(B['neck']);fz=np.minimum(blur(sk,6),1)*ss(cv2.distanceTransform(np.uint8(sk),cv2.DIST_L2,5)/45);fz=(fz*fz*(3-2*fz))[...,None];wf_=blur(fz[...,0],38)[...,None];sm_=blur(base*fz,38)/np.maximum(wf_,1e-3);sm_=np.where(wf_>.02,sm_,blur(base,60));base=base*fz+blur(sm_,10)*(1-fz);base=base*((jaw@LU)/l)[...,None]**B['neck_delight'];lc=blur(base,40);base=base*(jaw/(jaw@LU)/(lc/(lc@LU)[...,None]))**B['neck_even']
u=np.clip((-100-y)/50,0,1);base*=(1-.10*u)[...,None];an=an*ss((y+90)/7)*ss((-8-zz)/8);out=base*(1-an[...,None])+hn[...,:3]*an[...,None];cv2.imwrite('r2/img/Skin_Neck.png',np.uint8(np.clip(out,0,255)));print('neck seen %.0f%%'%(100*sk.mean()),'jaw',SK.round(),'neck',np.median(base[sk],0).round())
for s in 'LR':
    im=cv2.imread('m/img/Face_Auricle_%s.png'%s);lab=cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2LAB);t=cv2.cvtColor(np.float32(SK/255)[None,None],cv2.COLOR_BGR2LAB)[0,0];lab[...,1]=t[1]*1.12+(lab[...,1]-t[1]*1.12)*.75-B.get('ear_red',.5);cv2.imwrite('r2/img/Face_Auricle_%s.png'%s,np.uint8(np.clip(cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)*255,0,255)))
    cv2.imwrite('r2/img/Face_Globe_%s.png'%s,cv2.imread('m/img/Face_Globe_%s.png'%s))
# ---- hair shell
hh=np.load('hair_hull.npz');c0=hh['c']-OFF;R=hh['r'];LOW=float(hh['low']);NT,NP=160,240;TM=np.radians(156);th=np.linspace(1e-3,TM,NT);ph=np.linspace(-np.pi,np.pi,NP+1);Tg,Pg=np.meshgrid(th,ph,indexing='ij');Dr=np.stack([np.sin(Tg)*np.sin(Pg),np.cos(Tg),np.sin(Tg)*np.cos(Pg)],-1)
hull=map_coordinates(np.concatenate([R,R[:,:3]],1),[np.clip(Tg/LOW*(R.shape[0]-1),0,R.shape[0]-1),(Pg+np.pi)/2/np.pi*R.shape[1]],order=1)
rad=np.zeros((NT,NP+1))
for n in ('Face_Portrait','Skin_Neck'):
    v=mm(n)-c0;r=np.linalg.norm(v,axis=1);t=np.arccos(np.clip(v[:,1]/r,-1,1));p=np.arctan2(v[:,0],v[:,2]);Q=np.stack([(p+np.pi)/2/np.pi*NP,t/TM*(NT-1),r],1);T=G[n]['T'].astype(np.int64);T=T[np.ptp(Q[T,0],axis=1)<NP/3];Z=raster(Q,T,NT,NP+1,False)[2];rad=np.maximum(rad,np.where(Z<0,0,Z))
rad[:,0]=rad[:,-1]=np.maximum(rad[:,1],rad[:,-2]);S0=c0+Dr*hull[...,None];xx,yy,zz=S0[...,0],S0[...,1],S0[...,2];hd=c0+Dr*np.maximum(rad,60)[...,None];hx,hy,hz=hd[...,0],hd[...,1],hd[...,2]
I=np.interp;tk_front=I(hy,[-62,-20,0,12,30,45,60],[.6,.9,1.5,4,11,20,60]);tk_back=I(hy,[-88,-74,-50,-20,5,25,45],[.8,2,4.5,8,13,24,60]);tk_beh=I(hy,[-88,-60,-20,2,14,30,45],[.7,1.2,2.5,4,9,18,60]);wb=ss((-52-hz)/22);wf=ss((hz+14)/14);tk=wb*tk_back+(1-wb)*(wf*tk_front+(1-wf)*tk_beh);tk=np.where((abs(hx)<52)&(hz>30),60,tk)
rs_=np.where(rad>0,np.maximum(np.minimum(hull-B['inset'],rad+tk),rad+.6),hull-B['inset']);g2=gaussian_filter(rs_,(4,4),mode=('nearest','wrap'));g1=gaussian_filter(rs_,1.,mode=('nearest','wrap'));kk=ss((hy+5)/25);rs_=g2*kk+g1*(1-kk);rs_=np.maximum(rs_,rad+.5);rs_[:,-1]=rs_[:,0];SP=c0+Dr*rs_[...,None]
i=(np.arange(NT-1)[:,None]*(NP+1)+np.arange(NP)[None]).ravel();sT=np.concatenate([np.stack([i,i+NP+1,i+1],1),np.stack([i+1,i+NP+1,i+NP+2],1)]);suv=np.stack([(Pg+np.pi)/2/np.pi,Tg/TM],-1).reshape(-1,2);sN=normals(SP.reshape(-1,3),sT);sN*=np.sign((sN*Dr.reshape(-1,3)).sum(1).mean())
W,H=3072,1536;gx,gy=np.meshgrid((np.arange(W)+.5)/W*NP,(np.arange(H)+.5)/H*(NT-1));up=lambda a:np.stack([map_coordinates(a.reshape(NT,NP+1,3)[...,k],[gy,gx],order=1) for k in range(3)],-1);pos,nor=up(SP),up(sN);nor/=np.linalg.norm(nor,axis=2,keepdims=True);on=np.ones((H,W),bool)
c,seen=gather(pos,nor,on,'hair',14,prefer0=ss((58-abs(pos[...,0]))/22)*ss((pos[...,2]-35)/20),eps=9.)
x,y,zz=pos[...,0],pos[...,1],pos[...,2];al=np.where(seen,c[...,3]**.75,1.);skinzone=(zz>30)&(y<24)|(zz>12)&(y<-12)&(abs(x)<200)&(zz>40)
al=np.where(skinzone&(abs(x)<66),0,al);al=al*ss((y+84)/5);al=np.where((zz>-31)&(zz<8)&(y<3)&(y>-62),0,al);al=np.maximum(al,EDGE(y,zz)*(abs(x)>45));al=np.where((zz>-34)&(zz<15)&(y<-28),0,al);al=np.maximum(al,np.maximum(ss((y-78)/8)*(zz>0),ss((y-20)/10)*ss((10-zz)/10)*ss((y-I(zz,[-40,-10,10],[14,24,34]))/6)))
raw,_=gather(pos,nor,on,'skin',14,eps=9.);wd=np.array([np.sin(np.radians(61))*np.sin(np.radians(-172)),np.cos(np.radians(61)),np.sin(np.radians(61))*np.cos(np.radians(-172))]);q=pos-c0;q=q/np.linalg.norm(q,axis=2,keepdims=True);kw=ss((17-np.degrees(np.arccos(np.clip(q@wd,-1,1))))/8)[...,None];c[...,:3]=c[...,:3]*(1-kw)+raw[...,:3]*kw;np.savez('w2/shell.npz',SP=SP,rs=rs_,rad=rad,hull=hull,sN=sN,sT=sT,suv=suv,c0=c0,TM=TM,pos=pos.astype(np.float32),nor=nor.astype(np.float32));np.save('w2/shell_rgba.npy',np.dstack([c[...,:3],al]).astype(np.float32));np.save('w2/shell_seen.npy',seen)
o=c[...,:3]*al[...,None]+(1-al[...,None])*[120,200,120];o[~seen]*=[1.5,.7,.7];cv2.imwrite('w2/shell.jpg',cv2.resize(np.uint8(np.clip(o*1.5,0,255)),(1800,900),interpolation=cv2.INTER_AREA));print('shell seen %.0f%%'%(100*seen.mean()),round(time.time()-t0),'s')
