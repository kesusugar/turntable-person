"""shape.py NAME [stiffness 40] [rounds 6] : GNM fit -> her own shape (lids, corners, jaw, profile, ears, skull under the hair) by one smooth field -> shape.npz (P mm, balls)"""
import sys
from gh import *
H13=BASE+'parts/'; M=G(); P0=M.at(0); Tk=M.T[M.tile==1001]; vs=np.unique(Tk); inv=np.full(len(P0),-1); inv[vs]=np.arange(len(vs)); T=inv[Tk]; g=lambda n:M.g(n)[vs]; A0=P0[vs]
def our(n): z=np.load(H13+n+'.npz'); return z['P'].astype(float)*1000,z['T'].astype(np.int64),z['N'].astype(float)
OP,OT,ON=our('Face_Portrait'); NP,NT,NN=our('Skin_Neck'); c0,c45,c90=cam(V0),cam(V45),cam(V90); lids=PJ['refit']['lids']; px=PJ['refit']['px']
E=np.unique(np.sort(np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],1),axis=0)
def loop(m):
    e=E[m[E].all(1)]; nb={}; [nb.setdefault(a,[]).append(b) or nb.setdefault(b,[]).append(a) for a,b in e.tolist()]; s=next(iter(nb)); o=[s]; p=None
    while True:
        q=[a for a in nb[o[-1]] if a!=p and (len(o)<2 or a!=o[-2])]; q=[a for a in q if a not in o]; 
        if not q: break
        o.append(q[0])
    return np.array(o)
# both eyes alike: her two lid lines averaged as mirror pictures
AX=float(HN['axis_px']); mir=lambda a:np.array([[2*AX-x,y] for x,y in a]); lids={k:dict(v) for k,v in lids.items()}
for part in ('up','low'): lids['L'][part]=np.array(lids['L'][part],float)      # each eye on its own lines in the photograph; keys.py makes them level afterwards
exs=g('skin_exterior')&g('eye_sockets'); sw=g('eyelid_shrinkwrap'); balls={}; rings={}
ray=lambda c,x,y,z:(lambda f:np.array([(x-c['tx'])/(c['s']*f),-(y-c['ty'])/(c['s']*f),z]))(c['D']/(c['D']-z))
def unproject(c,x,y,z): q=ray(c,x,y,z); return rot(c).T@q+np.array(c['at'])
def onball(x,y,C,R,zf):
    """point of the ray through the pixel on the ball of radius R, else at depth zf"""
    z=C[2]
    for _ in range(12): p=unproject(c0,x,y,z); q=R*R-(p[0]-C[0])**2-(p[1]-C[1])**2; z=C[2]+np.sqrt(max(q,0)); 
    return unproject(c0,x,y,z if q>0 else C[2]),q>0
CR=HN.get('crease_mm',[.8,1.5,2.0,2.1,1.9,1.5])     # height of the crease above the lash line, inner to outer corner, mm
FWD=float(HN.get('eyes_forward',1.5))     # eyeballs and lids that much further forward than hair13's
Zh=raster(project(OP,c0),OT,1440,1080,False)[2]; w_=np.float32(Zh>-1e8); Zh=cv2.GaussianBlur(np.where(w_>0,Zh,0).astype(np.float32),(0,0),6)/(cv2.GaussianBlur(w_,(0,0),6)+1e-6)
IR=PJ['refit']['iris']; EX=[IR['L'][0]*1.5-3,IR['R'][0]*1.5+9]; EC=[IR['L'][0]*1.5-1,IR['R'][0]*1.5+2]
def fuller(x,y):
    """hair13's sockets are hollow: so much is added (mm) between brow and lid and beside the bridge"""
    e=0.
    for ex in EX: e=max(e,2.6*np.exp(-((x-ex)/75)**2-((y-518)/24)**2))
    return max(e,1.8*np.exp(-((abs(x-540)-45)/26)**2-((y-550)/42)**2))+FWD*.6*max(np.exp(-((x-EX[0])/80)**2-((y-590)/26)**2),np.exp(-((x-EX[1])/80)**2-((y-590)/26)**2))
gb_={s:our('Face_Globe_'+s)[0] for s in 'LR'}; cg={s:(a.min(0)+a.max(0))/2*[1,1,0]+[0,0,a[:,2].min()+16.6+FWD] for s,a in gb_.items()}; mxx=(AX*1.5-c0['tx'])/c0['s']; cm=(cg['L']+[2*mxx-cg['R'][0],cg['R'][1],cg['R'][2]])/2; cm[0]=(cg['L'][0]+2*mxx-cg['R'][0])/2; cg={s:np.array([c[0],c[1],cm[2]-.3]) for s,c in cg.items()}; print('balls',cg)
for s,l in (('L','R'),('R','L')):          # s: the person's side, l: the picture's
    a,_,_=our('Face_Globe_'+s); balls[s]=(cg[s],16.6)
    side=A0[:,0]>0 if s=='L' else A0[:,0]<0; r1=loop(sw&side); r2=loop(exs&~sw&side); r2=r2[[np.linalg.norm(A0[r2]-A0[a],axis=1).argmin() for a in r1]]; print(s,'ring',len(r1),len(set(r2)))
    k=len(r1); x=A0[r1,0]*(1 if s=='L' else -1); i0=int(x.argmin()); r1=np.roll(r1,-i0); r2=np.roll(r2,-i0); x=np.roll(x,-i0); i1=int(x.argmax()); y=A0[r1,1]
    if y[:i1].mean()<y[i1:].mean(): r1=np.r_[r1[:1],r1[1:][::-1]]; r2=np.r_[r2[:1],r2[1:][::-1]]; i1=k-i1
    rings[s]=(r1,r2,i1)
F=Field(A0,T,float(sys.argv[2]) if len(sys.argv)>2 else 40.); NV0=normals(A0,T); P=A0.copy(); FA=(M.z['W'][0][vs]<.35)&~g('ears')&~g('mouth_sock')&~g('eye_sockets'); Tf=T[FA[T].all(1)]
def outline(k):
    im=pic(k); l=cv2.cvtColor(np.float32(cv2.GaussianBlur(im,(0,0),1.2)/255),cv2.COLOR_BGR2LAB); bg=np.median(l[600:900,5:40].reshape(-1,3),0); return (np.linalg.norm((l-bg)*[.5,1,1],axis=2)>9).argmax(1)
v90=outline(V90); l45=cv2.cvtColor(np.float32(cv2.GaussianBlur(pic(V45),(0,0),1.)/255),cv2.COLOR_BGR2LAB); m45=np.uint8((l45[...,0]>52)&(l45[...,1]>5)&(l45[...,2]>8)); v45=cv2.morphologyEx(m45,cv2.MORPH_OPEN,np.ones((9,9),np.uint8)).argmax(1)
ed=np.array(PJ['refit']['edge'])*1.5; tr=cKDTree(OP); tn=cKDTree(NP); ear=g('ears'); up,lo=g('upper_lip'),g('lower_lip'); lipline=None
for it in range(int(sys.argv[3]) if len(sys.argv)>3 else 6):
    F.clear(); log=[]; far=[]; fn=[]; NV=normals(P,T)
    for s,l in (('L','R'),('R','L')):
        C,R=balls[s]; r1,r2,i1=rings[s]; n=len(r1)
        for part,idx in (('up',np.arange(0,i1+1)),('low',np.r_[np.arange(n,i1-1,-1)%n])):
            q=np.array(lids[l][part],float)*1.5; q=q if abs(q[0,0]-540)<abs(q[-1,0]-540) else q[::-1]; from scipy.interpolate import CubicSpline; t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; t/=t[-1]; cs=CubicSpline(t,q); a=A0[r1[idx]]; f=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1))]; f/=f[-1]
            for j,fi in zip(idx,f):
                x,y=cs(fi);  p,ok=onball(x,y,C,R+.22,0); mid=np.sin(np.pi*fi)**.5; zc=A0[r1[j],2]
                if part=='low' and j%n in (0,i1): continue
                rim=C+(p-C)/np.linalg.norm(p-C)*(R+.22); 
                corner=max(0.,1-min(fi,1-fi)/.10);  F.point(r1[j],p,60.)
                o=(p-C)/np.linalg.norm(p-C)*(.8 if part=='up' else .5)+np.array([0,.28 if part=='up' else -.28,0])*mid; F.point(r2[j],p+o,30.)
        # skin round the ball stays outside of it
        d=P-C; rr=np.linalg.norm(d,axis=1); need=np.where(g('eye_sockets'),R+.12,R+1.0); bad=np.where((rr<need)&(rr>1)&(np.linalg.norm(P-A0,axis=1)<40)&~np.isin(np.arange(len(P)),np.r_[r1,r2]))[0]
        for v in bad: u=d[v]/rr[v]; F.row(v,u,need[v]-(A0[v]-C)@u+.1,20.)
        log.append('in ball %d'%len(bad))
    (I,B,Z),Q=edge_rows(c0,P,Tf); m=(I>=0)&(Z>-25); er=[]
    for y,x0,x1 in ed[:-3]:
        y=int(y); xs=np.where(m[y])[0]; er+=[xs[0]-x0,xs[-1]-x1]; pin(F,c0,Q,Tf,I,B,y,xs[0],x0,6.); pin(F,c0,Q,Tf,I,B,y,xs[-1],x1,6.)
    for x in (500,515,530,540,550,565,580): y=np.where(m[:,x])[0].max(); yw=np.interp(x,*HN['chin_line']); pin(F,c0,Q,Tf,I,B,y,x,yw,6.,1); log.append('%+d'%(y-yw)) if x==540 else 0
    log.append('front %.1f'%np.abs(er).mean())
    for k_,c,v,rows,w in ((V90,c90,v90,range(HN['rows90'][0]+2,HN['rows90'][1],7),8.),(V45,c45,v45,range(*HN['rows45'],14),2.)):
        (I,B,Z),Q=edge_rows(c,P,T); e=[]
        for y in rows:
            xs=np.where(I[y]>=0)[0][0]; e.append(xs-v[y])
            if k_==V90 and (not abs(P[T[I[y,xs]]][:,0].mean())<6 or HN['nostril_rows'][0]<y<HN['nostril_rows'][1]): continue
            if abs(xs-v[y])<(12 if k_==V90 else 30): pin(F,c,Q,T,I,B,y,xs,v[y],w)
        log.append('side %.1f %+.0f'%(np.abs(e).mean(),max(e,key=abs)))
    # mouth: the line between the lips
    Q=project(P,c0); (I,B,Z),_=edge_rows(c0,P,T); lab=np.where(I>=0,np.where(up[T[I]].all(-1),1,np.where(lo[T[I]].all(-1),2,0)),0); e=[]
    for x in range(450,641,19):
        a=np.where(lab[:,x]==1)[0]; b=np.where(lab[:,x]==2)[0]
        if not len(a) or not len(b): continue
        yw=np.polyval(np.polyfit(*HN['lip_line'],2),x)
        for y in (a.max(),b.min()): pin(F,c0,Q,T,I,B,y,x,yw,3.,1)
        e.append((a.max()+b.min())/2-yw)
    log.append('lip line '+' '.join('%+.0f'%a for a in e))
    li=np.where(up|lo)[0]; 
    for sg,n in ((-1,'mouth_l'),(1,'mouth_r')): v=li[np.argmax(Q[li,0]*sg)]; log.append('corner %+.0f'%(Q[v,0]-px[n][0]*1.5)); t=unproject(c0,px[n][0]*1.5+sg*1.5,px[n][1]*1.5,P[v,2]); [F.row(v,np.eye(3)[a],t[a]-A0[v][a],4.) for a in (0,1)]
    # depth of the whole face front: hers (hair13, solved from the video), softly; GNM keeps the forms
    Rz=rot(c0)[2]; er_=[]
    for v in np.where(FA&(NV@Rz>.35))[0][::2]:
        x,y=Q[v,:2]
        if not (300<x<780 and 470<y<930) or min(np.linalg.norm((Q[v,:2]-[u,563])/[72,30]) for u in EC)<1: continue
        zt=Zh[int(y),int(x)]+fuller(x,y); er_.append(abs(zt-Q[v,2])); F.row(v,Rz,(P[v]-A0[v])@Rz+np.clip(zt-Q[v,2],-6,6),.05 if y>620 else .5)
    log.append('front depth %.1f'%np.mean(er_))
    # nose and cheeks stay where GNM's own fit saw them in the front picture (the pins at 90 and 45 degrees may only move them in depth)
    qa=project(A0,c0); ns=g('nose_region')
    for v in np.r_[np.where(ns)[0][::3],np.where(FA&~ns&(qa[:,1]>600)&(qa[:,1]<900)&(abs(qa[:,0]-540)<150))[0][::4]]:
        for a_ in (0,1): F.row(v,rot(c0)[a_],0.,.5 if ns[v] else .12)
    # ears into hair13's ear boxes
    for s in 'LR':
        a,_,_=our('Face_Auricle_'+s); v=np.where(ear&(A0[:,0]*(1 if s=='L' else -1)>0))[0]; b0,b1=A0[v].min(0),A0[v].max(0); c_0,c_1=a.min(0),a.max(0); t=(A0[v]-b0)/(b1-b0)*(c_1-c_0)+c_0
        for i,j in enumerate(v[::3]): F.point(j,t[::3][i],.25)
        if it==0: print('ear',s,'GNM box',b0.round(),b1.round(),'to',c_0.round(),c_1.round())
    # skull, temples and forehead under hair13's surface; the neck too
    scal=(~g('hockey_mask')&~ear&(A0[:,1]>1545)&~g('eye_sockets')&~g('mouth_sock')); fore=(g('forehead_region')|g('left_temple_region')|g('right_temple_region'))
    for v in np.where(scal|fore)[0][::2]:
        _,j=tr.query(P[v]); n=ON[j]; gap=(OP[j]-P[v])@n; far.append(gap); (F.row(v,n,(P[v]-A0[v])@n+np.clip(gap,-9,9)-(1. if scal[v] else 0.),.5) if n@NV[v]>.6 and abs(gap)<30 else None)
    for v in np.where((A0[:,1]<1462)&(A0[:,1]>1338))[0][::3]: _,j=tn.query(P[v]); n=NN[j]; gap=(NP[j]-P[v])@n; fn.append(gap); (F.row(v,n,(P[v]-A0[v])@n+np.clip(gap,-9,9)-.3,.2) if n@NV[v]>.7 and abs(gap)<30 else None)
    log.append('skull gap %.1f neck %.1f'%(np.abs(far).mean(),np.abs(fn).mean())); d=F.solve(); w_=np.linalg.norm(d,axis=1).argmax(); log.append('max at %s'%A0[w_].round()); P=A0+d; print(it,' | '.join(log),'| moved mean %.1f max %.1f'%(np.linalg.norm(d,axis=1).mean(),np.linalg.norm(d,axis=1).max()))
for s in 'LR':
    C,R=balls[s]; d=P-C; rr=np.linalg.norm(d,axis=1); need=np.where(g('eye_sockets'),R+.10,R+.45); b=(rr<need)&(rr>1); P[b]=C+d[b]/rr[b][:,None]*need[b][:,None]; print(s,'pushed out',b.sum())
Ppre=P0.copy(); Ppre[vs]=P
# the double lid as a real fold: a flat strip above the lash line, a groove along the crease, the skin above it laid over
for s in 'LR':
    C,R=balls[s]; r1,r2,i1=rings[s]; o_=1 if s=='L' else -1; e=P[r2[:i1+1]]; xs=e[:,0]*o_; q_=np.argsort(xs); xs,ys_=xs[q_],e[q_,1]; v=np.where((g('left_orbital_region' if s=='L' else 'right_orbital_region'))&~g('eye_sockets')&(P[:,1]>C[1]-9))[0]; xo=P[v,0]*o_; dd=P[v,1]-np.interp(xo,xs,ys_); t_=(xo-xs[0])/(xs[-1]-xs[0]); c_=np.interp(t_,[0,.15,.45,.8,1,1.15],CR); k_=sm(t_,.02,.18)*(1-sm(t_,1.02,1.2))*(dd>.2); u=(P[v]-C)/np.linalg.norm(P[v]-C,axis=1,keepdims=True); h_=k_*(-.70*np.exp(-((dd-c_)/.45)**2)+.60*np.exp(-((dd-c_-1.15)/.75)**2)-.15*np.exp(-((dd-c_*.5)/.6)**2)); P[v]+=u*h_[:,None]; rr=np.linalg.norm(P[v]-C,axis=1); b=rr<R+.35; P[v[b]]=C+(P[v[b]]-C)/rr[b][:,None]*(R+.35); print(s,'fold: points in the groove',((abs(dd-c_)<.45)&(k_>.5)).sum(),'over it',((abs(dd-c_-1.15)<.7)&(k_>.5)).sum())
# mouth inside goes with the skull/jaw: the mean shift of the lips
full=P0.copy(); full[vs]=P; li=up|lo; sh=(P-A0)[li].mean(0); tg=M.g('teeth')|M.g('gums')|M.g('tongue'); full[tg]+=sh; print('mouth inside moved',sh.round(1))
fl=np.cross(A0[T[:,1]]-A0[T[:,0]],A0[T[:,2]]-A0[T[:,0]]); f2=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); print('triangles turned over',((fl*f2).sum(1)<0).sum())
bad=((fl*f2).sum(1)<0); vb=np.unique(T[bad]); print('turned over: '+', '.join('%s %d'%(n,g(n)[T[bad]].all(1).sum()) for n in ('ears','eye_sockets','mouth_sock','left_orbital_region','right_orbital_region','nose_region','upper_lip')),'max neck y',P[vb].min(0).round(),P[vb].max(0).round())
np.savez(D+'/shape.npz',Ppre=Ppre,P=full,P0=P0,vs=vs,T=T,CL=balls['L'][0],CR=balls['R'][0],R=16.6,rL1=vs[rings['L'][0]],rL2=vs[rings['L'][1]],rR1=vs[rings['R'][0]],rR2=vs[rings['R'][1]],iL=rings['L'][2],iR=rings['R'][2])
