"""geo2.py : r2\\parts from m\\parts: profile touched up from both side outlines, skull drawn into the hair, new neck, collar"""
import json,numpy as np,cv2,shutil,glob,os
from ras import *; from scipy.ndimage import gaussian_filter1d,gaussian_filter,map_coordinates
EY=1549.4829;OFF=np.array([0,EY,0]);F=np.load('fit.npz');C={k:{**v,'at':np.array(v['at'])} for k,v in json.loads(str(F['cams'])).items()}
ld=lambda n:dict(np.load('m/parts/%s.npz'%n));z=ld('Face_Portrait');P=z['P']*1000.-OFF;T=z['T'].astype(np.int64)
# --- profile
A=np.load('head/alpha.npy',mmap_mode='r');ys=np.arange(-100,26.);D=[]
for k,sg in ((150,1),(264,-1)):
    c=C['h%03d'%k];a=cv2.resize(np.array(A[k//3]),None,fx=1.5,fy=1.5,interpolation=cv2.INTER_CUBIC)>128;I,_,Z=raster(project(P+OFF,c),T,*a.shape,False);m=I>=0;d=[]
    for y in ys:
        v=int(c['ty']-c['s']*y);e=lambda q:(np.flatnonzero(q[v]).max() if sg>0 else -np.flatnonzero(q[v]).min());a1,b1=e(a),e(m);d.append(np.nan if (sg>0 and a1>1070) else (a1-b1)/c['s'])
    D.append(d);print(k,round(np.degrees(c['yaw'])),[round(x,1) for x in d[::6]])
D=np.array(D);dm=np.nanmean(D,0);dm=np.clip(dm,-2.5,3.2);g=(ys>-96)&(ys<-54)|(ys>-24)&(ys<4)
dm=np.where((ys<-54)&(ys>-66),dm*.35,dm);dz=gaussian_filter1d(np.where(g,dm,0),3.);x,y,zz=P.T;w=np.exp(-(x/np.where(y<-40,17,8))**4*.7)*np.clip((zz-60)/12,0,1);P[:,2]+=np.interp(y,ys,dz,0,0)*w;print('profile moved, most',abs(dz).max())
# --- skull into the hair
h=np.load('hair_hull.npz');c0=h['c']-OFF;R=h['r'];nt,np_=R.shape;LOW=float(h['low'])
def ang(X): v=X-c0;r=np.linalg.norm(v,axis=1);return r,np.arccos(np.clip(v[:,1]/r,-1,1)),np.arctan2(v[:,0],v[:,2])
def samp(M,t,p): return map_coordinates(np.concatenate([M,M[:,:3]],1),[np.clip(t/LOW*(nt-1),0,nt-1),(p+np.pi)/2/np.pi*np_%np_],order=1)
r,t,p=ang(P);lim=samp(gaussian_filter(R,2,mode=('nearest','wrap')),t,p)-np.interp(P[:,1],[-90,-62,-30,10,45],[1,3.5,6,9,13]);w=np.clip((P[:,1]-62)/14,0,1);w=np.maximum(w,np.clip((-20-P[:,2])/18,0,1));r2=r-w*np.maximum(r-lim,0);P=c0+(P-c0)*(r2/r)[:,None];print('skull drawn in most',(r-r2).max())
# --- neck : rings, (half width left/right of centre x0, front z, back z) read off yaw 0, 90, 180
Y=[-30,-50,-70,-88,-110,-130,-150,-175,-205];XL=[-56,-59,-59,-57,-55,-55,-58,-66,-80];XR=[54,57,57,55,55,56,59,66,80];ZF=[20,30,38,42,43,38,30,27,30];ZB=[-84,-76,-67,-63,-64,-67,-71,-76,-80]
from scipy.interpolate import PchipInterpolator as PI
yr=np.linspace(-30,-200,86);ph=np.linspace(-np.pi,np.pi,161);f=lambda a:PI(Y[::-1],a[::-1])(yr)[:,None];cs,sn=np.cos(ph)[None],np.sin(ph)[None];xl,xr,zf,zb=map(f,(XL,XR,ZF,ZB));zc=(zf+zb)/2-4
e=.92;sg=lambda a:np.sign(a)*abs(a)**e;X=np.where(sn<0,-xl,xr)*sg(sn);Zc=zc+np.where(cs>0,zf-zc,zc-zb)*sg(cs);Yg=np.repeat(yr[:,None],161,1)
# throat: a soft Adam's apple and the two neck cords
Zc+=1.8*np.exp(-((yr[:,None]+133)/9)**2-(X/9)**2)*(cs>0)
# joined softly to the head behind the jaw: the greater of the two, rounded
ax=np.stack([0*yr,yr,(zc[:,0])],1);hr=np.zeros_like(X);sc=6.;b=np.deg2rad(2.25)
q=P;tri=T;an=lambda X_,Y_,Z_:np.arctan2(X_,Z_-np.interp(Y_,yr[::-1],zc[::-1,0]))
Q=np.stack([(an(*q.T)+np.pi)/2/np.pi*160,(-30-q[:,1])/2.,np.hypot(q[:,0],q[:,2]-np.interp(q[:,1],yr[::-1],zc[::-1,0]))],1);ok=(q[:,1]<-20)&(q[:,1]>-112);tt=T[ok[T].all(1)];sp=np.ptp(Q[tt,0],axis=1)<30;_,_,ZZ=raster(Q,tt[sp],86,161,False);hr=np.where(ZZ<0,0,ZZ)
nr=np.hypot(X,Zc-zc);k=7.;aph=abs(np.degrees(ph))[None];side=np.clip((aph-62)/22,0,1);hh=np.where(hr>0,hr,nr-30);diff=hh-nr;sm=np.where(abs(diff)<k,np.maximum(hh,nr)+(k-abs(diff))**2/(4*k),np.maximum(hh,nr));near=(hr>0)&(diff<10);tgt=np.where(near,sm+.3,np.where(diff>=10,nr,nr));tgt=np.where(diff>=10,hh-1.5,tgt);up=np.clip((yr[:,None]+112)/12,0,1);nr2=nr+(gaussian_filter(np.where(hr>0,tgt,nr),(1.2,1.2))-nr)*side*up
X*=nr2/nr;Zc=zc+(Zc-zc)*nr2/nr;N=np.stack([X,Yg,Zc],-1);i=np.arange(85)[:,None]*161+np.arange(160)[None];i=i.ravel();nT=np.concatenate([np.stack([i,i+161,i+1],1),np.stack([i+1,i+161,i+162],1)]);uv=np.stack(np.meshgrid(np.linspace(0,1,161),np.linspace(0,1,86)),-1).reshape(-1,2)
def nrm(P_,T_):
    n=normals(P_,T_);c=P_-P_.mean(0);return n if (n*c).sum(1).mean()>0 else -n
def save(n,P_,T_,uv_,N_): np.savez('r2/parts/%s.npz'%n,P=((P_+OFF)/1000).astype(np.float32),T=T_.astype(np.int32),uv=uv_.astype(np.float32),N=N_.astype(np.float32))
NP=N.reshape(-1,3);NN=nrm(NP,nT);save('Skin_Neck',NP,nT,uv,NN)
nf=normals(P,T);nf*=np.sign((nf*z['N']).sum(1).mean());save('Face_Portrait',P,T,z['uv'],nf)
for n in ('Face_Auricle_L','Face_Auricle_R','Face_Globe_L','Face_Globe_R'): shutil.copy('m/parts/%s.npz'%n,'r2/parts/%s.npz'%n)
# --- collar: stand + turned-down leaf, open V in front
na=96;pa=np.linspace(-np.pi*.965,np.pi*.965,na);an_=abs(np.degrees(pa));top=np.interp(180-an_,[0,30,60,90,120,150,175],[-150,-137,-122,-108,-96,-88,-86]) # angle measured from the front opening
pa2=np.pi-abs(pa);fr=np.degrees(np.pi-abs(pa))  # 0 at front
phc=np.where(pa<0,pa+np.pi,pa-np.pi);  # azimuth, 0 = front ; opening there
phc=np.linspace(np.radians(9),np.radians(351),na);af=np.degrees(np.minimum(phc,2*np.pi-phc));top=np.interp(af,[0,20,45,75,100,130,155,180],[-166,-152,-137,-120,-107,-94,-88,-86.5])
def ring(y,off): 
    xl_,xr_,zf_,zb_=[np.interp(y,Y[::-1],a[::-1]) for a in (XL,XR,ZF,ZB)];zc_=(zf_+zb_)/2-4;s_,c_=np.sin(phc),np.cos(phc);return np.stack([np.where(s_<0,-xl_,xr_)*np.sign(s_)*abs(s_)**e+off*s_,y,zc_+np.where(c_>0,zf_-zc_,zc_-zb_)*np.sign(c_)*abs(c_)**e+off*c_],1)
ln=np.interp(af,[0,40,90,180],[44,40,34,33]);rows=[ring(top-34,2.0),ring(top-10,2.4),ring(top-1.2,3.4),ring(top,4.6),ring(top-1.,6.),ring(top-8,8.),ring(top-20,10.5),ring(top-ln*.9,13.),ring(top-ln,13.2),ring(top-ln-.6,12.),ring(top-ln+6,9.),ring(top-ln-14,12.5),ring(top-ln-30,20.)]
CP=np.stack(rows);nr_=len(rows);i=(np.arange(nr_-1)[:,None]*na+np.arange(na-1)[None]).ravel();cT=np.concatenate([np.stack([i,i+na,i+1],1),np.stack([i+1,i+na,i+na+1],1)]);cu=np.stack(np.meshgrid(np.linspace(0,1,na),np.linspace(0,1,nr_)),-1).reshape(-1,2);CP=CP.reshape(-1,3);cn=normals(CP,cT);m=slice(na*6,na*7);s=np.sign((cn[m]*np.stack([np.sin(phc),0*phc,np.cos(phc)],1)).sum());save('Collar',CP,cT,cu,cn*s)
rs=np.random.RandomState(1);im=np.ones((512,1024,3),np.float32)*[52,33,27];im*=1+.05*rs.randn(512,1024,1)+.05*(np.arange(1024)[None,:,None]%4<2);vv=np.linspace(0,1,512)*(nr_-1);im[(abs(vv-7.0)<.05)]*=.55;cv2.imwrite('r2/img/Collar.png',np.uint8(np.clip(im,0,255)));print('neck',NP.min(0).round(),NP.max(0).round())
