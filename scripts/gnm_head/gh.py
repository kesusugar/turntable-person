"""shared of the gnm_head tools: the GNM mesh in our mm space, smooth displacement fields from constraints, picture outlines"""
import sys,os,json; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..',q) for q in ('gnm','chain')]
from g import *
import scipy.sparse as sp; from scipy.sparse.linalg import splu; from scipy.spatial import cKDTree; from scipy.ndimage import gaussian_filter1d
def sm(x,a,b): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
class Field:
    """smooth displacement of mesh P,T that obeys soft constraints: rows (vertices k, coefficients k x 3, wanted value, weight)"""
    def __init__(s,P,T,stiff=1.):
        s.P=P; s.n=n=len(P); e=np.unique(np.sort(np.r_[T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]],1),axis=0); l=np.linalg.norm(P[e[:,0]]-P[e[:,1]],axis=1)+1e-3; w=1/l
        A=sp.coo_matrix((np.r_[w,w],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr(); d=np.asarray(A.sum(1)).ravel()+1e-12; h=np.asarray(sp.coo_matrix((np.r_[l,l],(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),(n,n)).tocsr().sum(1)).ravel()/np.maximum(np.bincount(e.ravel(),minlength=n),1)+1e-6
        L=sp.diags(1/h**2)@(sp.diags(1/d)@A-sp.eye(n)); s.K=sp.kron(stiff*100*(L.T@sp.diags(h**2)@L)+1e-5*sp.eye(n),sp.eye(3)).tocsc(); s.r=[]
    def clear(s): s.r=[]
    def row(s,v,c,val,w): s.r.append((np.atleast_1d(v),np.atleast_2d(c),val,w))
    def point(s,v,t,w):
        for a in range(3): c=np.zeros(3); c[a]=1; s.row(v,c,t[a]-s.P[v][a],w)
    def solve(s):
        I=np.concatenate([np.full(v.size*3,i) for i,(v,_,_,_) in enumerate(s.r)]); J=np.concatenate([(v[:,None]*3+np.arange(3)).ravel() for v,_,_,_ in s.r]); C=sp.coo_matrix((np.concatenate([c.ravel() for _,c,_,_ in s.r]),(I,J)),(len(s.r),3*s.n)).tocsr(); w=np.array([r[3] for r in s.r],float); t=np.array([r[2] for r in s.r],float)
        return splu((s.K+C.T@sp.diags(w)@C).tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True)).solve(C.T@(w*t)).reshape(-1,3)
def edge_rows(c,P,T,H=1440,W=1080): Q=project(P,c); return raster(Q,T,H,W,False),Q
def pin(F,c,Q,T,I,B,y,x,want,w,ax=0):
    """the surface point seen at pixel (x,y) shall come to `want` along picture axis ax"""
    t=T[I[y,x]]; u,v=B[y,x]; b=np.array([1-u-v,u,v]); q=b@Q[t]; f=c['D']/(c['D']-q[2]); R=rot(c); s=c['s']*f*(1 if ax==0 else -1); now0=b@(F.P[t]); g=s*R[ax]; base=(c['tx'] if ax==0 else c['ty'])+g@(now0-c['at']); F.row(t,b[:,None]*g/c['s'],(want-base)/c['s'],w)
