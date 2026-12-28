"""(GNM's environment) step2.py NAME : PnP + fitter, ONE identity over all pictures, with OUR focal length held fixed (person.json gnm.focal, px of the full picture; 0 = GNM's own guess: wrong by a factor of 4 on these videos). gnm: steps 2000, prior .02 -> NAME/gnm/fit.npz, fit.pkl"""
import sys,os,time,json,pickle,dataclasses; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','chain')); from person import get; import numpy as np,jax,jax.numpy as jnp
D,CF=get(sys.argv[1]); CG=CF['gnm']; OUT=D+'/gnm/fit'
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import first_order_fitter,forward,optimizer
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import presets
from gnm.shape import gnm_jax,gnm_numpy
n=int(CG.get('steps',2000)); fo=float(CG['focal']); t=time.time(); g=gnm_loader.load_gnm_from_remote(gnm_numpy.GNM,version=gnm_numpy.GNMMajorVersion.V4,variant=gnm_numpy.GNMVariant.HEAD); gj=gnm_jax.GNM.from_gnm(g)
c,p=jax.tree_util.tree_map(jnp.asarray,pickle.load(open(D+'/gnm/obs.pkl','rb')))
if fo: p=p.replace(camera=p.camera.replace(focal_length=p.camera.focal_length.replace(value=jnp.full_like(p.camera.focal_length.value,fo),optimize=False)))
c,p=pnp_initializer.GNMPnPInitializer(gnm_np=g).process(c,p); print('pnp',time.time()-t,'focal',p.camera.focal_length.value.ravel()[:4],p.camera.focal_length.optimize,flush=True)
st=[dataclasses.replace(s,num_steps=n,learning_rate=presets.warmup_cosine_schedule(n)) for s in presets.same_person_preset()]
f=first_order_fitter.FirstOrderFitter(stages=tuple(st),forward_fn=lambda parameters,collection:forward.landmark_fitting_forward(gnm_jnp=gj,parameters=parameters,collection=collection),losses=face_losses.build_face_loss(gnm_np=g,overrides={'identity_prior.weight':float(CG['prior'])} if CG.get('prior') else None),verbose=False)
t=time.time(); c,p=f.process(c,p); print('fit',n,'steps',time.time()-t,'s',flush=True)
a=lambda x:np.asarray(x.value); q=p.gnm; idn,ex,ro,tr=a(q.identity),a(q.expression),a(q.rotations),a(q.translation); F=ex.shape[1]; cam=p.camera; print(idn.shape,ex.shape,ro.shape,tr.shape,'focal',a(cam.focal_length).ravel()[:3],'pp',a(cam.principal_point).ravel()[:4],'id rms',np.sqrt((idn**2).mean()),abs(idn).max())
out=forward.landmark_fitting_forward(gnm_jnp=gj,parameters=p,collection=c); 
E,K=[np.asarray(z) for z in cam.get_opencv_matrices()[:2]] if hasattr(cam,'get_opencv_matrices') else (0,0)
try:
    lp=c.landmarks; print([k for k in dir(out) if k[0]!='_'][:40]); print([k for k in dir(lp) if k[0]!='_'][:60])
except Exception as e: print(e)
pickle.dump(jax.tree_util.tree_map(np.asarray,(c,p)),open(OUT+'.pkl','wb'))
np.savez(OUT,identity=idn,expression=ex,rotations=ro,translation=tr,focal=a(cam.focal_length),pp=a(cam.principal_point),E=E,K=K); print('saved')
