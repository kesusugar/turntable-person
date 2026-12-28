"""shared by our own tools: the person (first argument), the GNM mesh in our space (mm), cameras, pictures. Pictures: NAME/f/fNNN.png, 1080 x 1440 (pictures.py)"""
import sys,json,os; sys.path[:0]=[os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','chain')]
import numpy as np,cv2; from person import get,SHARED; D,PJ=get(sys.argv[1]); GD=D+'/gnm/'; BASE=D+'/base/'
from ras import *; from scipy.spatial.transform import Rotation as Ro
C=json.load(open(D+'/cams.json')); os.path.exists(D+'/cams_fix.json') and C.update(json.load(open(D+'/cams_fix.json'))); cam=lambda k:C['h%03d'%k]
V0,V45,V90=PJ['three']; HN=PJ['hand']          # numbers of the front, 45 and 90 degree pictures; hand-read pixel places
def pic(k):
    i=cv2.imread(D+'/f/f%03d.png'%k); assert i is not None,'missing picture f/f%03d.png: run pictures.py'%k; return i
def ours(n): z=np.load(BASE+'parts/%s.npz'%n); return z['P'].astype(float)*1000,z['T'].astype(np.int64),z
class G:
    def __init__(s): s.z=np.load(GD+'mesh.npz'); a=np.load(GD+'al.npz'); s.q,s.e=a['q'],a['e']; s.gn=list(s.z['gn']); s.T=s.z['T'].astype(np.int64); s.tile=s.z['tile']; s.F=list(s.z['frames'])
    def g(s,n): return s.z['groups'][s.gn.index(n)]>.5
    def mm(s,b): q=s.q; return Ro.from_rotvec(q[3:6]).apply(b-s.e*[0,1,1])*q[6]*1000+q[:3]+[0,1549.48,0]
    def at(s,frame,b=None):
        """a picture's face with its eyes turned as fitted, mm"""
        k=s.F.index(frame); b=(s.z['bind'][k] if b is None else b).copy(); J=s.z['joints']
        for i,n in ((2,'left_eye'),(3,'right_eye')): m=s.g(n); b[m]=Ro.from_rotvec(s.z['rot'][k][i]).apply(b[m]-J[i])+J[i]
        return s.mm(b)
    def split(s,tiles):
        """parts for Blender: corners by uv -> vertex index, triangles, uv (0..1, v down)"""
        m=np.isin(s.tile,tiles); t=s.T[m]; uv=s.z['uv'][m]%1.0000001; k=np.c_[t.reshape(-1),np.round(uv.reshape(-1,2)*1e5)].astype(np.int64); u,i,inv=np.unique(k,axis=0,return_index=True,return_inverse=True); w=uv.reshape(-1,2)[i].copy(); w[:,1]=1-w[:,1]; return u[:,0],inv.reshape(-1,3),w
def over(f,bg=(136,133,130)): q=cv2.imread(f,-1).astype(np.float32); a=q[...,3:]/255; return np.uint8(q[...,:3]*a+np.array(bg)*(1-a))
def texl(i,u):
    n=len(u); k=-(-n//4096); v=np.zeros((k*4096,2),np.float32); v[:n]=u; return tex(i,v.reshape(k,4096,2)).reshape(-1,3)[:n]
