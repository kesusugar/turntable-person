"""skin15.py : leftover fringe marks out of the face picture (forehead, outer corners of the lids, strokes in the brows, their blunt tails); places in texels of body/work/game/face.jpg, crop from (253,149)"""
import cv2,os,shutil,numpy as np; OX,OY=253,149
sm=lambda x,a,b:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def poly(sh,*ps):
    m=np.zeros(sh,np.uint8); [cv2.fillPoly(m,[np.int32(p)+[OX,OY]],1) for p in ps]; return m
def run(G):
    from ras import raster
    S=1536; f=np.load(G+'face.npz'); P=(f['P']-[0,1.468,-.014])/.96*1000+[0,1549.48,0]; uv=f['uv']*S; T=f['T'].astype(np.int64); I,B,_=raster(np.c_[uv-.5,0*uv[:,:1]],T,S,S,False); t=T[np.maximum(I,0)]; u,v=B[...,:1],B[...,1:]; return None,P[t[...,0]]*(1-u-v)+P[t[...,1]]*u+P[t[...,2]]*v,I>=0
def fix(G):
    from crown import paint; os.path.exists(G+'face_before.jpg') or shutil.copyfile(G+'face.jpg',G+'face_before.jpg'); im=cv2.imread(G+'face_before.jpg').astype(np.float32); S=im.shape[0]; sh=(S,S); Y,X=np.mgrid[:S,:S]; X=X-OX; Y=Y-OY; g=lambda x,s:cv2.GaussianBlur(np.float32(x),(0,0),s)
    browL=[(228,92),(340,94),(395,128),(412,158),(398,170),(330,140),(226,132)]; mir=lambda p:[(1034-x,y) for x,y in p]; browR=mir(browL); L=im.mean(2)
    fore=poly(sh,[(20,-125),(978,-125),(975,60),(860,110),(800,100),(800,140),(650,178),(640,205),(560,215),(470,215),(396,205),(385,178),(236,140),(228,100),(140,110),(25,60)]); eye=poly(sh,[(146,140),(212,146),(210,178),(196,206),(188,236),(150,240)],[(806,166),(815,158),(850,150),(925,160),(925,300),(890,310),(860,250),(836,230),(838,200)])
    bad=(cv2.dilate(np.uint8((fore|eye|poly(sh,browL,browR))>0),np.ones((3,3)))>0)
    clean=(~bad)|((fore>0)&(poly(sh,browL,browR)==0)&(L>118)&(abs(X-512)>300)|((fore>0)&(Y<30)&(L>140)&(Y>-70)))          # skin to take the tone from
    clean&=(L>118)&(Y>-90)&(Y<330); w=np.float32(clean); num=im*w[...,None]; lo=np.zeros_like(im); k=np.zeros(sh,np.float32)
    for s in (16,34,70,140): h=g(w,s); f=np.clip(1-k,0,1)*sm(h,.02,.30); lo+=g(num,s)/np.maximum(h,1e-4)[...,None]*f[...,None]; k+=f
    lo/=np.maximum(k,1e-3)[...,None]; lo=g(lo,14); rs=np.random.RandomState(3); n=g(rs.randn(S,S),.9)-g(rs.randn(S,S),2.5); lo=lo+(n/n.std()*1.3)[...,None]
    # the photograph's own brow (her right one), laid straight: columns = along it. The stretch under the strands and the tail the fringe hid are filled with its own columns; the other brow is its mirror image
    cx=[186,205,225,245,262,300,340,370,398,412]; ph=lambda x:np.interp(x,[232,262,300,340,370,398,412],[112,113,117,126,137,146,151]); to=lambda x:np.interp(x,cx,[127,119.5,114.5,112.5,113,117,126,136.5,145,149]); hs=np.interp
    xs=np.arange(180,416); t=np.arange(-26,27); src=lambda x,tq:cv2.remap(im,np.float32(x+OX),np.float32(ph(x)+tq+OY),cv2.INTER_CUBIC); lof=lambda x,tq:cv2.remap(lo,np.float32(x+OX),np.float32(ph(x)+tq+OY),cv2.INTER_LINEAR)
    def strip(x,tq): q=src(x,tq); b=lof(x,tq); return np.clip((b.mean(2)-q.mean(2))/78.,0,1)*(1-sm(-tq,15,19))*(1-sm(tq,11.5,14.5))
    TQ,XQ=np.meshgrid(t.astype(float),xs.astype(float),indexing='ij'); th=np.interp(XQ,[186,200,220,245,300,398],[.10,.26,.52,.84,1.,1.])*1.08; q0=TQ/th
    own=strip(np.clip(XQ,238,400),q0); fromL=strip(np.clip(XQ-50,238,300),q0); fromR=strip(np.clip(XQ+44,346,398),q0); tail=strip(np.clip(XQ+54,238,300),q0); mid=fromL*(1-sm(XQ,306,342))+fromR*sm(XQ,306,342); w=sm(XQ,298,306)*(1-sm(XQ,342,350)); A=own*(1-w)+mid*w; w=1-sm(XQ,240,252); A=A*(1-w)+tail*w; A=A*np.interp(XQ,[186,200,230,370,396,410],[.45,.8,1.,1.,.92,.10]); A=np.clip(.98*np.clip(A*1.20,0,1)**.95+.55*(A-cv2.GaussianBlur(np.float32(A),(0,0),3)),0,.86)
    out=im.copy(); fm=g(cv2.erode(np.uint8((fore|eye|poly(sh,browL,browR))>0),np.ones((5,5))),5.)[...,None]; out=out*(1-fm)+lo*fm
    tt_=Y-to(X); al=cv2.remap(np.float32(A),np.float32(X-180),np.float32(tt_+26),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*((X>=181)&(X<=414)); al=g(al,.5)
    B=lambda q,b:q*(1-b[...,None])+np.array([24.,34.,60.])*b[...,None]; M=np.float32([[-1,0,1034+2*OX],[0,1,1]]); out=B(out,al); out=B(out,cv2.warpAffine(al,M,(S,S)))
    # the bright bar over the upper lip: half of what it stands out
    _,Q,mk=run(G); z=np.exp(-((Q[...,0]/13)**2+((Q[...,1]-1490)/6.5)**2)**2)*mk*(Q[...,2]>40); l=out.mean(2); ex=np.maximum(l-g(l,16),0)*(out[...,1]>out[...,2]*.60); print('lip bar, stands out by',round(float(ex[z>.5].max()),1)); out=out*(1-(g(ex,.8)*.55*z/np.maximum(l,1))[...,None])
    out=np.clip(out,0,255); cv2.imwrite(G+'face.jpg',np.uint8(out+.5),[1,90]); cv2.imwrite('skin.jpg',np.uint8(out[OY-60:OY+363,OX:OX+998]))
