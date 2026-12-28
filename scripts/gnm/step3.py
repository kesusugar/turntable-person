"""(GNM's environment) step3.py NAME : NAME/gnm/fit.pkl -> NAME/gnm/mesh.npz: meshes of a fit for our own tools: neutral identity, each picture's expression in the bind pose, projected points, landmarks seen and fitted"""
import sys,pickle,json,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','chain')); from person import get; import numpy as np,jax,jax.numpy as jnp
D,CF=get(sys.argv[1])
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import forward
from gnm.shape import gnm_jax,gnm_numpy
g=gnm_loader.load_gnm_from_remote(gnm_numpy.GNM,version=gnm_numpy.GNMMajorVersion.V4,variant=gnm_numpy.GNMVariant.HEAD); gj=gnm_jax.GNM.from_gnm(g)
c,p=jax.tree_util.tree_map(jnp.asarray,pickle.load(open(D+'/gnm/fit.pkl','rb'))); A=np.asarray
o=forward.landmark_fitting_forward(gnm_jnp=gj,parameters=p,collection=c); V2=A(o.camera.project(o.vertices)); idn=A(p.gnm.identity.value).reshape(-1,g.identity_dim)[0]
lp=c.landmarks; print({k:getattr(getattr(lp,k),'shape',None) for k in dir(lp) if k[0]!='_' and hasattr(getattr(lp,k,None),'shape')})
z=dict(neutral=A(gj.vertex_positions_bind_pose(idn,np.zeros(g.expression_dim,np.float32))),bind=A(o.just_expression_vertices)[0,:,0],posed=A(o.vertices)[0,:,0],v2=V2[0,:,0],lm2=A(o.landmarks_2d)[0,:,0],rot=A(p.gnm.rotations.value).squeeze(),joints=A(gj.joint_positions_bind_pose(idn)),
 T=g.triangles,uv=g.triangle_uvs,tile=g.triangle_udim_tiles,groups=A(g.vertex_groups),gn=np.array([str(x) for x in g.vertex_group_names]),W=A(g.skinning_weights),identity=idn,expression=A(p.gnm.expression.value).squeeze(),frames=np.array(json.load(open(D+'/gnm/obs.pkl.json'))['frames']))
z['lm_coordinates']=A(lp.points)[0,:,0]
for k in ('weights','sigmas','uncertainties','confidences'):
    if hasattr(lp,k): z['lm_'+k]=A(getattr(lp,k)).squeeze()
np.savez_compressed(D+'/gnm/mesh.npz',**z); print({k:v.shape for k,v in z.items()}); print(list(z['gn']))
