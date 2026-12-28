"""(GNM's environment) step1.py NAME : pictures, face boxes, landmarks, first pose for GNM. Reads person.json: face (video) and gnm.frames -> NAME/gnm/obs.pkl"""
import sys,time,json,pickle,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','chain')); from person import get; import cv2,numpy as np
D,CF=get(sys.argv[1]); V=CF['face']; FR=CF['gnm']['frames']; os.makedirs(D+'/gnm',exist_ok=True); OUT=D+'/gnm/obs.pkl'
T={}; t0=time.time()
def tick(n):
    global t0; T[n]=round(time.time()-t0,1); t0=time.time(); print(n,T[n],flush=True)
import jax
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as cm, parameters as pm, parameter_container as pc
from gnm.prediction.fitter.processors import box,gmr as gp,intrinsics,landmark_weights,landmarks as lp,pnp_initializer,image_io
from gnm.prediction.fitter.scenarios import collection_builder,scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr,landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
tick('imports')
cap=None if os.path.isdir(V) else cv2.VideoCapture(V); im=[]
for k in FR: im.append(cv2.cvtColor(cv2.imread(V+'/%03d.png'%k) if cap is None else (cap.set(cv2.CAP_PROP_POS_FRAMES,k),cap.read()[1])[1],cv2.COLOR_BGR2RGB))
print(im[0].shape); tick('pictures')
v=dict(version=gnm_numpy.GNMMajorVersion.V4,variant=gnm_numpy.GNMVariant.HEAD)
g=gnm_loader.load_gnm_from_remote(gnm_numpy.GNM,**v); lm=landmarks.LandmarkModel.from_remote(preset=catalog.LandmarkModelPreset.VIT_LARGE,**v); tick('load landmarks')
P=pc.ParameterSharing
b=collection_builder.CollectionBuilder.from_scenario(scenario.Scenario.SINGLE_PERSON_IMAGES,gnm_np=g,image_processor=image_io.ImageProcessor.from_images(im),camera_sharing=pm.CameraSharing(intrinsics=P.PER_VIEW,extrinsics=P.PER_VIEW))
c,p=cm.Collection(),pm.FittingParameters()
c,p=b.processors[0].process(c,p)
c,p=box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=lm)).process(c,p); tick('boxes')
c,p=lp.DenseLandmarksProcessor(model=lm,refinement_steps=0).process(c,p); tick('landmarks')
del lm; import gc; gc.collect()
for q in (*b.processors[1:],landmark_weights.OutOfFrameWeightsProcessor(),intrinsics.IntrinsicsFromImageSizeProcessor()): c,p=q.process(c,p)
gm=gmr.GMRModel.from_remote(preset=catalog.GMRModelPreset.VIT_LARGE,signature='inference_with_camera_to_image',**v); tick('load gmr')
c,p=gp.GMRProcessor(model=gm,gnm_np=g).process(c,p); tick('gmr'); del gm; gc.collect()
print(jax.tree_util.tree_map(lambda x:getattr(x,'shape',x),p.gnm)); print(jax.tree_util.tree_map(lambda x:getattr(x,'shape',x),c.landmarks))
pickle.dump(jax.tree_util.tree_map(np.asarray,(c.replace(image=None),p)),open(OUT,'wb')); json.dump(dict(frames=FR,times=T),open(OUT+'.json','w')); print('saved')
