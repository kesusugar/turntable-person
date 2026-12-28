"""keys.py NAME : her expression keys on the full GNM mesh, lashes, light eyes, mouth inside -> m/parts/*.npz (near), far/*.npz, keys.npz"""
import sys
from gh import *; from atlas import atlas
[os.makedirs(D+q,exist_ok=True) for q in ('/m/parts','/m/img','/far')]; M=G(); z=dict(np.load(D+'/shape.npz')); P=z['P'].copy(); R=float(z['R']); red=np.load(SHARED+'/reduced.npz'); row,root=red['row'],red['root']; sk=M.tile==1001; T3=M.T[sk]; X=np.load(SHARED+'/xr.npz'); nm=list(X['names']); rt=Ro.from_rotvec(M.q[3:6]).as_matrix().T*M.q[6]*1000
bs=lambda **k:sum(X['basis'][nm.index(a)]*v for a,v in k.items())@rt; g=M.g; orb=lambda s:g(('left' if s=='L' else 'right')+'_orbital_region'); sock=g('eye_sockets')&~g('skin_exterior')
c_=lambda s:z['C'+s]; unit=lambda v:v/(np.linalg.norm(v,axis=-1,keepdims=True)+1e-9)
def params(s):
    """lid edge points: (indices, 0..1 from the inner corner) of the upper and the lower lid, for both rows"""
    r1,r2,i1=z['r%s1'%s],z['r%s2'%s],int(z['i'+s]); n=len(r1); o=[]
    for idx in (np.arange(0,i1+1),np.arange(n,i1-1,-1)%n): f=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P[r1[idx]],axis=0),axis=1))]; o.append((r1[idx],r2[idx],f/f[-1]))
    return o
def pocket(Pq):
    """two rows of skin that run from the lid's edge back behind the lid, close to the ball"""
    Pq=Pq.copy()
    for s in 'LR':
        C=c_(s); r1=z['r%s1'%s]; mid=unit(P[r1].mean(0)-C)
        for k in (1,2,3):
            v=np.where(sock&(row==k)&((P[:,0]>0)==(s=='L')))[0]; e=Pq[root[v]]-C; rr=np.linalg.norm(e,axis=1,keepdims=True); d=e/rr; away=d-mid*(d@mid)[:,None]; away=unit(away+1e-6); Pq[v]=C+unit(d+away*.10*k)*(np.maximum(R+.25,np.minimum(rr,R+.5))-.0)
    return Pq
# rest expression: an even gentle smile that reaches the eyes, a slightly narrower nose (the skin is baked before this, so it goes along)
rest=np.zeros_like(P)
for s in 'lr': rest+=bs(**{'lip_corner_puller_'+s:.13,'cheek_raiser_'+s:.25,'lid_tightener_'+s:.15})
rest[g('eyes')|g('teeth')|g('gums')|g('tongue')]=0; up_l=np.r_[[z['r%s%d'%(s,k)][:int(z['i'+s])+1] for s in 'LR' for k in (1,2)]].ravel() if 0 else np.concatenate([z['r%s%d'%(s,k)][:int(z['i'+s])+1] for s in 'LR' for k in (1,2)]); rest[up_l]=0
LV={}; dy=(z['CL'][1]-z['CR'][1])/2      # both eyes on one level and mirror places: half the difference each
for s,sg in (('L',-1),('R',1)): LV[s]=np.array([0,sg*dy,0])
nw=P[g('nose_region')]; nx=nw[nw[:,2].argmax(),0]; w_=np.exp(-((P[:,0]-nx)/21)**4-((P[:,1]-1509)/21)**4)*(P[:,2]>60); rest[:,0]-=.075*(P[:,0]-nx)*w_; rest[:,2]-=2.*np.exp(-((abs(P[:,0])-50)/15)**2-((P[:,1]-1522)/20)**2)*(P[:,2]>15); Q=P+rest
for s in 'LR':
    e=Q-z['C'+s]; r_=np.linalg.norm(e,axis=1); r0_=np.linalg.norm(P-z['C'+s],axis=1); b=(r_<r0_)&(r_>5)&(r0_<R+8)&(P[:,2]>40); Q[b]=z['C'+s]+e[b]/r_[b][:,None]*r0_[b][:,None]
for s in 'LR':
    d_=Q-z['C'+s]; Q=Q+np.exp(-(np.hypot(d_[:,0],d_[:,1]*1.2)/27)**4)[:,None]*(d_[:,2]>-20)[:,None]*LV[s]; z['C'+s]=z['C'+s]+LV[s]
P=pocket(Q)
vs=z['vs']; inv=np.full(len(P),-1); inv[vs]=np.arange(len(vs)); T=inv[T3]; keys={}; BACK=1.3
def outside(Q,s,need,w=1.):
    C=c_(s); d=Q-C; r=np.linalg.norm(d,axis=1); m=(orb(s)|(g('eye_sockets')&((P[:,0]>0)==(s=='L'))))&(r<need)&(r>5); Q=Q.copy(); Q[m]=C+d[m]/r[m][:,None]*(need[m] if np.ndim(need) else need)[:,None] if np.ndim(need) else C+d[m]/r[m][:,None]*need; return Q
lash_fr={}
for s in 'LR':
    C=c_(s); (u1,u2,fu),(l1,l2,fl)=params(s); base=bs(**{'eyes_closed_'+s.lower():1.}); base[g('eyes')|g('teeth')|g('gums')|g('tongue')]=0; F=Field(P[vs],T,6.); t=lambda f,a,ff:np.stack([np.interp(f,ff,a[:,i]) for i in range(3)],1); d0=np.zeros_like(P)
    U,Lw=P[u1],P[l1]
    def close(f): a,b=t(f,U,fu),t(f,Lw,fl); r=np.minimum(np.linalg.norm(a-C,axis=1),np.linalg.norm(b-C,axis=1)); d=unit(unit(a-C)*.16+unit(b-C)*.84); return d,np.maximum(np.linalg.norm(a-C,axis=1),R)
    want={}
    for v1,v2,f,up in ((u1,u2,fu,1),(l1,l2,fl,0)):
        d,rr=close(f); e=np.sin(np.pi*np.clip(f,0,1))[:,None]**.5; Q=C+d*np.maximum(rr,R+.15)[:,None]+d*(.75 if up else .15)*e; dn=np.array([0,-1.,0]); 
        for a,b in zip(v1,Q+(dn*.12*e if up else dn*0)): want[a]=b
        for a,b in zip(v2,Q+d*(.85 if up else .55)*e+(dn*.35*e if up else dn*.45*e)): want[a]=b
    for v in (l1[0],l1[-1],l2[0],l2[-1]): want[v]=P[v]
    # the strip between rim and crease keeps its height: it rolls with the rim, the plain skin above unfolds
    o_=1 if s=='L' else -1; xs=P[u2][:,0]*o_; q_=np.argsort(xs); vv=np.where(orb(s)&~g('eye_sockets')&(P[:,1]>C[1]-9))[0]; xo=P[vv,0]*o_; dd=P[vv,1]-np.interp(xo,xs[q_],P[u2][q_,1]); tt=np.interp(xo,xs[q_],fu[q_]); cc=np.interp(tt,[0,.15,.45,.8,1],[.8,1.5,2.0,2.1,1.9])
    for v,d_,t_,c1 in zip(vv,dd,tt,cc):
        if .05<d_<c1+.9 and .06<t_<.96 and v not in want: a0=np.array([np.interp(t_,fu,P[u2][:,i]) for i in range(3)]); a1=np.array([np.interp(t_,fu,np.array([want[k] for k in u2])[:,i]) for i in range(3)]); rl=Ro.align_vectors([unit(a1-C)],[unit(a0-C)])[0]; want[v]=C+rl.apply(P[v]-C)*1.02
    for v,b in want.items(): F.point(inv[v],P[v]+(b-P[v]-base[v]),50.)
    far=np.linalg.norm(P[vs]-C,axis=1)>31; 
    for v in np.where(far)[0][::3]: F.point(v,P[vs][v],5.)
    for it in range(5):
        full=np.zeros_like(P); full[vs]=F.solve(); Q=P+base+full; d=Q-C; r=np.linalg.norm(d,axis=1); need=R+1.15; b=np.where(orb(s)&~g('eye_sockets')&(r<need)&(d[:,2]>0))[0]
        for v in b: u=d[v]/r[v]; F.row(inv[v],u,(need-r[v]+.05)+u@full[v],15.)
    print(s,'blink: skin points under the need after the last pass',len(b)); Q=pocket(Q); keys['eyeBlink'+('Left' if s=='L' else 'Right')]=Q-P
S_={'L':'Left','R':'Right'}
keys['jawOpen']=bs(jaw_drop=.72,lower_lip_depressor_l=.10,lower_lip_depressor_r=.10)
keys['mouthClose']=bs(lips_toward=.72)
keys['mouthPucker']=bs(lip_pucker_l=.9,lip_pucker_r=.9)
keys['browInnerUp']=bs(inner_brow_raiser_l=.9,inner_brow_raiser_r=.9)
for s in 'LR':
    l=s.lower(); keys['mouthSmile'+S_[s]]=bs(**{'lip_corner_puller_'+l:.62,'dimpler_'+l:.12,'cheek_raiser_'+l:.18}); keys['cheekSquint'+S_[s]]=bs(**{'cheek_raiser_'+l:.75,'lid_tightener_'+l:.35}); keys['browDown'+S_[s]]=bs(**{'brow_lowerer_'+l:.95}); keys['browOuterUp'+S_[s]]=bs(**{'outer_brow_raiser_'+l:.95})
for n,d in keys.items():
    if 'Blink' in n: continue
    d[g('eyes')]=0; Q=P+d
    for s in 'LR':
        r0=np.linalg.norm(P-c_(s),axis=1); near_=np.linalg.norm(d,axis=1)>.02; q2=outside(Q,s,np.minimum(r0,np.where(g('eye_sockets'),R+.13,R+.7))); Q=np.where(near_[:,None],q2,Q)
    keys[n]=np.where((np.linalg.norm(d,axis=1)>.02)[:,None],pocket(Q)-P,0)
order=['jawOpen','eyeBlinkLeft','eyeBlinkRight','mouthSmileLeft','mouthSmileRight','browOuterUpLeft','browOuterUpRight','browInnerUp','browDownLeft','browDownRight','cheekSquintLeft','cheekSquintRight','mouthClose','mouthPucker']
for n in order: print(n,'max mm %.1f'%np.linalg.norm(keys[n],axis=1).max(),end='; ')
# weights of the skeleton from hair13's parts
js=[np.load(BASE+'parts/%s.npz'%n) for n in ('Face_Portrait','Skin_Neck')]; tr=cKDTree(np.concatenate([a['P'][::5]*1000 for a in js])); JJ=np.concatenate([a['J'][::5] for a in js]); WW=np.concatenate([a['W'][::5] for a in js])
def bones(p): d,j=tr.query(p,k=8); w8=np.zeros((len(p),64)); [np.add.at(w8,(np.arange(len(p)),JJ[j[:,a],b]),WW[j[:,a],b]/8) for a in range(8) for b in range(4)]; o=np.argsort(-w8,1)[:,:4]; w=np.take_along_axis(w8,o,1); return o.astype(np.uint8),(w/w.sum(1,keepdims=True)).astype(np.float32)
os.makedirs(D+'/far',exist_ok=True)
def save_(f,p,t,uv,nr,ks={},head=False,**kw):
    j,w=bones(p); 
    if head: j=np.tile(np.uint8([6,5,4,0]),(len(p),1)); w=np.tile(np.float32([1,0,0,0]),(len(p),1))
    g_=np.cross(p[t[:,1]]-p[t[:,0]],p[t[:,2]]-p[t[:,0]]); fl=(g_*nr[t].sum(1)).sum(1)<0; t=np.where(fl[:,None],t[:,[0,2,1]],t)
    np.savez_compressed(f,P=(p/1000).astype(np.float32),T=t.astype(np.int32),uv=np.float32(uv),N=np.float32(nr),J=j,W=w,**{'key_'+n:np.float32(d/1000) for n,d in ks.items() if abs(d).max()>.01},**kw)
NF=normals(P,T3)
for s in 'LR':       # the lids' thin edges: normals from the ball, not from their slivers
    e_=np.concatenate([z['r%s1'%s],z['r%s2'%s]]); NF[e_]=unit(unit(P[e_]-c_(s))+.35*NF[e_]*0+np.array([0,0,.35])); v_=np.where(sock&((P[:,0]>0)==(s=='L')))[0]; NF[v_]=unit(P[v_]-c_(s))
vn,vf=red['near_v'],red['far_v']
KN={n:normals(P+d,T3)-NF for n,d in keys.items()}
save_(D+'/m/parts/Face_Portrait.npz',P[vn],red['near_T'],atlas(red['near_uv']),NF[vn],{n:keys[n][vn] for n in order},**{'kn_'+n:np.float32(KN[n][vn]) for n in order})
save_(D+'/far/Face_Portrait.npz',P[vf],red['far_T'],atlas(red['far_uv']),NF[vf])
# mouth inside: the ten-tooth arches of our finished characters (mouth_parts.py), laid behind her own lips; the lower row goes with GNM's jaw
import mouth_parts as mp
pxr=PJ['refit']['px']; c0=cam(V0); li=np.where(g('upper_lip')|g('lower_lip'))[0]; tl=cKDTree(P[li][:,:2]); pc=[np.array(pxr[n],float)*1.5 for n in ('mouth_l','lip_mid','mouth_r')]; X_=[(a[0]-c0['tx'])/c0['s'] for a in pc]; Y_=[1549.48-(a[1]-c0['ty'])/c0['s'] for a in pc]; lp=np.polyfit(X_,Y_,2); mx=(X_[0]+X_[2])/2; line=lambda x:np.polyval(lp,np.asarray(x)*1000+mx)/1000
def lip(x): x=np.atleast_1d(np.asarray(x,float))*1000+mx; dd,jj=tl.query(np.c_[x,np.polyval(lp,x)],k=6); o=P[li][jj][...,2].mean(1)/1000; return o if len(o)>1 else o[0]
low=np.where(g('lower_teeth_and_gums'))[0]; A_=np.linalg.lstsq(np.c_[P[low],np.ones(len(low))],keys['jawOpen'][low],rcond=None)[0]; ps=mp.inside((X_[2]-X_[0])/2000,line,lip); pic_m,_r=mp.ramps(256,256); cv2.imwrite(D+'/m/img/Face_Mouth.png',np.uint8(np.clip(pic_m*[.96,.97,.98],0,255))); tot=0; ZS=cv2.erode(raster(project(P,c0),T3,1440,1080,False)[2],np.ones((9,9)))
for n,kind in (('Teeth','teeth'),('Gums','gum'),('Tongue','tongue')):
    V=[];U_=[];TT=[];KK=[];b0=0
    for nm_,p,u_,t,fo in ps:
        if kind not in nm_: continue
        p=p*1000+[mx,0,0]; V.append(p); U_.append(u_); TT.append(t+b0); KK.append((np.c_[p,np.ones(len(p))]@A_)*(fo/.82)); b0+=len(p)
    V=np.concatenate(V); t=np.concatenate(TT); qv=project(V,c0); zs=ZS[np.clip(qv[:,1].astype(int),0,1439),np.clip(qv[:,0].astype(int),0,1079)]; V[:,2]-=np.maximum(V[:,2]-(zs-3.2),0)*(abs(V[:,0]-mx)<30); NN_=normals(V,t); cc=V.mean(0); f_=(NN_[:,2]*(1 if kind!='tongue' else 0)+NN_[:,1]*(1 if kind=='tongue' else 0)).sum(); NN_=NN_*np.sign(f_) if kind!='teeth' else NN_; tot+=len(t); save_(D+'/m/parts/Face_%s.npz'%n,V,t,np.concatenate(U_),NN_,{'jawOpen':np.concatenate(KK)},True)
print('mouth inside triangles',tot)# eyes: rings about the axis, hair13's ball with its cornea
def eye(s,rings,seg):
    e=np.load(D+'/eye_%s.npz'%s); fr_=e['frame']; C=z['C'+s]; a=np.load(BASE+'parts/Face_Globe_L.npz')['P']*1000.; v=a-((a.min(0)+a.max(0))/2*[1,1,0]+[0,0,a[:,2].min()+16.6]); rr=np.linalg.norm(v,axis=1); tr_=cKDTree(v/rr[:,None]); th=[0]; ph=[0]; tr3=[]
    for i,q in enumerate(rings):
        st=1+i*seg
        for j in range(seg): th.append(q); ph.append(2*np.pi*(j+.5*(i%2))/seg); k=(j+1)%seg; tr3+=([[0,st+j,st+k]] if i==0 else [[st-seg+j,st+j,st+k if 0 else st+j],] and ([[st-seg+j,st+j,st-seg+k],[st+j,st+k,st-seg+k]] if i%2 else [[st-seg+j,st+j,st+k],[st-seg+j,st+k,st-seg+k]]))
    th=np.radians(np.array(th,float)); ph=np.array(ph); d=np.c_[np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)]@fr_; dd,j=tr_.query(d,k=6); r=(rr[j]*(1/(dd+.01))).sum(1)/(1/(dd+.01)).sum(1); p=C+d*r[:,None]; t=np.array(tr3); N=normals(p,t); N*=np.sign((N*d).sum(1))[:,None]; q=np.degrees(th)/100*.5; return p,t,np.c_[.5+q*np.cos(ph),.5-q*np.sin(ph)],N
for s in 'LR':
    for out,rg,seg in ((D+'/m/parts/',(8,16,22,27,34,48,66,86),16),(D+'/far/',(24,60,86),8)): p,t,uv,N=eye(s,rg,seg); save_(out+'Face_Globe_%s.npz'%s,p,t,uv,N,{'eyeBlink'+S_[s]:np.tile([0,0,-BACK],(len(p),1))},True)
    print('eye triangles',s,len(t))
    # lashes: tapered hairs on the front edge of the lids; they turn with the lid
    C=c_(s); (u1,u2,fu),(l1,l2,fl)=params(s); K=keys['eyeBlink'+S_[s]]; rs=np.random.RandomState(7); cx=P[u1][:,0].mean(); sd=1 if s=='L' else -1
    for part,v2,v1,f,ln in (('Upper',u2,u1,fu,(3.5,6.4)),):
        n=19 if part=='Upper' else 13; ff=np.linspace(.04,.99,n); at=lambda A,v:np.stack([np.interp(ff,f,A[v][:,i]) for i in range(3)],1); r0=.55*at(P,v2)+.45*at(P,v1); r1_=r0+.55*at(K,v2)+.45*at(K,v1); upS=1 if part=='Upper' else -1; st=np.linspace(0,1,4)[:,None]; V=[];KK=[]
        for i in range(n):
            fan=(ff[i]-.42)*(1.3 if upS>0 else 1.)*sd; L=.88*(ln[0]+(ln[1]-ln[0])*sm(ff[i],.05,.8)); dr=unit(np.array([fan,.12*upS,1.])); q=r0[i]+L*(st*dr*.86+st**1.9*np.array([fan*.25,(.66 if upS>0 else -.62),-.12])); da,db=unit(r0[i]-C),unit(r1_[i]-C); ax_=np.cross(da,db); sn=np.linalg.norm(ax_); V.append(q); KK.append(r1_[i]+Ro.from_rotvec(ax_/(sn+1e-9)*np.arcsin(min(sn,1))*(.80 if upS>0 else 1.)).apply(q-r0[i])-q)
        V=np.concatenate(V); i_=np.arange(4*n).reshape(n,4); a,b,c,d_=i_[:-1,:-1].ravel(),i_[1:,:-1].ravel(),i_[1:,1:].ravel(),i_[:-1,1:].ravel(); TT=np.r_[np.c_[a,b,c],np.c_[a,c,d_]]; uv=np.stack([np.repeat(ff,4)*.5*.996+.001+(0 if s=='L' else .5),np.tile(st[:,0],n)*.99+.005],1); save_(D+'/m/parts/Face_%sLashes_%s.npz'%(part,s),V,TT,uv,np.tile(unit(np.array([0,.4*upS,1.])),(len(V),1)),{'eyeBlink'+S_[s]:np.concatenate(KK)},True)
np.savez_compressed(D+'/keys.npz',P=np.float32(P),**{n:np.float32(keys[n]) for n in order})
# does the ball look through the lids? front and 45 degrees, blink at 1/4 .. 1
for w in (0,.25,.5,.75,1.):
    o=[]
    p=P[vn]+w*(keys['eyeBlinkLeft']+keys['eyeBlinkRight'])[vn]; t=red['near_T']
    for k in (V0,V45):
        c={**cam(k)}; c.update(tx=(c['tx']-540)*2+540,ty=(c['ty']-560)*2+700,s=c['s']*2); a=raster(project(p,c),t,1440,1080,False); e=np.concatenate([np.load(D+'/m/parts/Face_Globe_%s.npz'%s)['P']*1000.-[0,0,w*BACK] for s in 'LR']); te=np.load(D+'/m/parts/Face_Globe_L.npz')['T']; te=np.r_[te,te+len(e)//2]; b=raster(project(e,c),te,1440,1080,False); see=(b[0]>=0)&(b[2]>a[2]); cc=cv2.connectedComponentsWithStats(np.uint8(see))[2][1:,4]; o.append('%d px in %d pieces'%(see.sum(),(cc>3).sum()))
    print('blink',w,o)
