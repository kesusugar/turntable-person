"""reduce.py NAME : (once; any fitted person gives the topology) ONE reduction of the GNM topology for everybody -> TP_WORK/shared/reduced.npz. Half-edge collapses only: every kept point is a GNM point, so positions, keys, weights of any person are picked with near_v / far_v.
Error summed over the neutral face and six expressions; dense at lids, lips, nose; uv seams kept."""
from gh import *; import heapq,time
t0=time.time(); M=G(); N=M.z['neutral'].astype(float)*1000; X=np.load(SHARED+'/xr.npz'); nm=list(X['names']); Bx=X['basis']*1000.; b=lambda *n:sum(Bx[nm.index(a)] for a in n)
SH=np.stack([N,N+b('jaw_drop'),N+.7*b('lip_corner_puller_l','lip_corner_puller_r','cheek_raiser_l','cheek_raiser_r'),N+b('eyes_closed_l','eyes_closed_r'),N+.7*b('lip_pucker_l','lip_pucker_r'),N+b('outer_brow_raiser_l','outer_brow_raiser_r','inner_brow_raiser_l','inner_brow_raiser_r')],1); K=SH.shape[1]
def collapse(T,U,uv,goals,w):
    """T triangles (points), U the same triangles' uv corners"""
    T=T.copy(); U=U.copy(); alive=np.ones(len(T),bool); n=len(N); H=np.concatenate([SH,np.ones((n,K,1))],2); Q=np.zeros((n,K,4,4)); vt=[set() for _ in range(n)]
    for i,t in enumerate(T): [vt[v].add(i) for v in t]
    a,b_,c=(H[T[:,i],:,:3] for i in range(3)); nr=np.cross(b_-a,c-a); ar=np.linalg.norm(nr,axis=2,keepdims=True); nr=nr/(ar+1e-9); pl=np.concatenate([nr,-(nr*a).sum(2,keepdims=True)],2); q=(pl[...,:,None]*pl[...,None,:])*(ar[...,None]/2+.02); [np.add.at(Q,T[:,i],q) for i in range(3)]
    e=np.sort(np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],1); ue,ct=np.unique(e,axis=0,return_counts=True); bd=np.zeros(n,bool)
    for (i,j) in ue[ct==1]:
        bd[[i,j]]=True; d=SH[j]-SH[i]; f=[x for x in vt[i]&vt[j]][0]; m=np.cross(d,nr[f]); L=np.linalg.norm(m,axis=1,keepdims=True)+1e-9; m=m/L; p=np.concatenate([m,-(m*SH[i]).sum(1,keepdims=True)],1); qq=(p[:,:,None]*p[:,None,:])*L[:,None]*10; Q[i]+=qq; Q[j]+=qq
    ver=np.zeros(n,int); nb=lambda v:{x for t in vt[v] for x in T[t]}-{v}; heap=[]
    def cost(u,v): h=H[v]; d=N[u]-N[v]; return (w[u]*(np.einsum('ki,kij,kj->',h,Q[u],h)+.004*(d@d)),u,v,ver[u],ver[v])
    for i,j in ue: heap+=[cost(i,j),cost(j,i)]
    heapq.heapify(heap); cnt=len(T); out={}; S2=lambda p:(p[1,0]-p[0,0])*(p[2,1]-p[0,1])-(p[1,1]-p[0,1])*(p[2,0]-p[0,0])
    for goal in goals:
        while cnt>goal and heap:
            c_,u,v,a_,b2=heapq.heappop(heap)
            if ver[u]!=a_ or ver[v]!=b2 or not vt[u]: continue
            sh=vt[u]&vt[v]
            if not sh or (bd[u] and (not bd[v] or len(sh)!=1)): continue
            if len(nb(u)&nb(v))!=len(sh): continue
            wm={}; ok=True
            for t in sh: wm[U[t][list(T[t]).index(u)]]=U[t][list(T[t]).index(v)]
            rest=vt[u]-sh; new=[]
            for t in rest:
                k=list(T[t]).index(u); 
                if U[t][k] not in wm: ok=False; break
                T2=T[t].copy(); T2[k]=v; U2=U[t].copy(); U2[k]=wm[U[t][k]]
                for s in (0,3): 
                    A,B2=N[T[t]] if s==0 else SH[T[t],3],N[T2] if s==0 else SH[T2,3]; n1=np.cross(A[1]-A[0],A[2]-A[0]); n2=np.cross(B2[1]-B2[0],B2[2]-B2[0]); l1,l2=np.linalg.norm(n1),np.linalg.norm(n2)
                    if s==0 and (n1@n2<.25*l1*l2 or l2<.03*max(np.linalg.norm(B2[i]-B2[i-1]) for i in range(3))**2): ok=False
                if uv is not None and S2(uv[U[t]])*S2(uv[U2])<=0: ok=False
                if not ok: break
                new.append((t,T2,U2))
            if not ok: continue
            for t in sh: alive[t]=False; [vt[x].discard(t) for x in T[t]]
            for t,T2,U2 in new: T[t]=T2; U[t]=U2; vt[v].add(t)
            vt[u]=set(); Q[v]+=Q[u]; ver[v]+=1; cnt-=len(sh)
            for x in nb(v): heapq.heappush(heap,cost(x,v)); heapq.heappush(heap,cost(v,x))
        out[goal]=(T[alive].copy(),U[alive].copy()); print('goal',goal,'got',alive.sum(),'%.0f s'%(time.time()-t0),flush=True)
    return out
g=M.g; W=np.full(len(N),1.); hm=g('hockey_mask'); W[:]=.10; W[hm]=1.2; W[g('ears')]=.5; W[g('mouth_sock')]=.25; W[g('forehead_region')]=.5; W[g('nose_region')]=2.5
for n,x in (('left_orbital_region',5),('right_orbital_region',5),('upper_lip_region',2.5),('lower_lip_region',2.),('upper_lip',7),('lower_lip',7)): W[g(n)]=x
exs=g('skin_exterior')&g('eye_sockets'); W[exs]=60.
sk=M.tile==1001; T=M.T[sk]; uvc=M.z['uv'][sk].astype(float); r=np.round(uvc.reshape(-1,2)*1e6).astype(np.int64); uq,ix,U=np.unique(np.c_[T.reshape(-1),r],axis=0,return_index=True,return_inverse=True); uv=uvc.reshape(-1,2)[ix]; U=U.reshape(-1,3)
# only two rows of the pocket behind the lids stay: row number of every socket point, and the point of the lid's edge it hangs on
sw=g('eyelid_shrinkwrap'); so=g('eye_sockets')&~g('skin_exterior'); E=np.unique(np.sort(np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],1),axis=0); row=np.where(sw,0,99); root=np.where(sw,np.arange(len(N)),-1)
for k in (1,2,3):
    for i,j in np.r_[E,E[:,::-1]]:
        if so[j] and row[i]==k-1 and row[j]>k-1 and (row[j]==99): row[j]=k; root[j]=root[i]
keep=~((so&(row>2))[T].any(1)); print('pocket dropped',(~keep).sum(),'left',keep.sum()); T,U=T[keep],U[keep]; W[so&(row<=2)]=3.
o=collapse(T,U,uv,[12600,1340],W); R={}
for name,goal in (('near',12600),('far',1340)): t,u=o[goal]; k,i=np.unique(u,return_inverse=True); R[name+'_uv']=uv[k]; R[name+'_v']=uq[k,0]; R[name+'_T']=i.reshape(-1,3)
# mouth inside: teeth, gums, tongue
for n,til,goal in (('teeth',1006,840),('gums',1006,220),('tongue',1007,180)):
    t=M.T[M.tile==til]; te=g('teeth')[t].all(1); t=t if n=='tongue' else t[te] if n=='teeth' else t[~te]; f,_=collapse(t,t,None,[goal],np.ones(len(N)))[goal]; v,i=np.unique(f,return_inverse=True); R[n+'_v']=v; R[n+'_T']=i.reshape(-1,3)
np.savez(SHARED+'/reduced.npz',**R,row=row,root=root); print({k:v.shape for k,v in R.items()})
for n in ('near','far'): t=R[n+'_v'][R[n+'_T']]; print(n,'face',hm[t].all(1).sum(),'orbital',(g('left_orbital_region')|g('right_orbital_region'))[t].all(1).sum(),'lips',(g('upper_lip')|g('lower_lip'))[t].all(1).sum(),'nose',g('nose_region')[t].all(1).sum(),'ears',g('ears')[t].all(1).sum(),'lid edge points',len(np.unique(R[n+'_v'][exs[R[n+'_v']]])))
