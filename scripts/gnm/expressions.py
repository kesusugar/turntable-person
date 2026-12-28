"""(GNM's environment) expressions.py : the 68 named expression shapes of GNM's OpenXR head -> TP_WORK/shared/xr.npz (once for everybody)"""
import sys,os; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','chain')); from person import SHARED; import numpy as np
os.makedirs(SHARED,exist_ok=True)
from gnm.shape import gnm_numpy
V=gnm_numpy.GNMMajorVersion.V4
x=gnm_numpy.GNM.from_remote(version=V,variant=gnm_numpy.GNMVariant.OPENXR_HEAD); n=[str(a) for a in x.expression_names]; print(n); print(x.identity_dim,x.template_vertex_positions.shape if hasattr(x,'template_vertex_positions') else '')
h=gnm_numpy.GNM.from_remote(version=V,variant=gnm_numpy.GNMVariant.HEAD); print('template same, max mm',abs(h.template_vertex_positions-x.template_vertex_positions).max()*1000)
B=np.asarray(x.expression_basis); np.savez_compressed(SHARED+'/xr.npz',names=np.array(n),basis=B); print(B.shape)
