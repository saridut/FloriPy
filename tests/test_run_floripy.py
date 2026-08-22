#!/usr/bin/env python

import sys
import os
import math
from pathlib import Path
import numpy as np

floripy_path = Path('../floripy')
sys.path.append(floripy_path)

import floripy
from floripy.models import miura_sheet as miura
from floripy.mathutils import xform as tr


restart = False

#Create model instance-------------------
fn_model = os.path.abspath('model_miura.yaml')
fn_traj = os.path.abspath('traj.h5')
fn_xmf = os.path.abspath('traj.xml')
fn_data = os.path.abspath('data.csv')

if not restart:
    a = 1.0; b = 1.0
    alpha = 84; beta = 60.0
    tiling = (1,1)
    phi = 0; theta = 0; psi = 90
    
    ms = miura.MiuraSheet.create(a, b, math.radians(alpha),
                                math.radians(beta), tiling=tiling)
    euler = np.deg2rad(np.array([phi, theta, psi]))
    q = tr.euler_to_quat(euler, seq='XYZ', world=True)
    ms.set_orientation(q)
    ms.to_mbs(fn_model)
    time_start = 0.0
else:
    mst = miura.MiuraSheetTrajectory.create(fn_traj, fn_model)
    nframes = len(mst)
    time_last_frame, ms = mst.get_frame(nframes-1)
    ms.to_mbs(fn_model)
    mst.close()
    time_start = time_last_frame

##Set up simulation options -------------------------
fn_sim_options = os.path.abspath('./sim_options.yaml')
options = floripy.SimOptions()
options.set_fn_model(fn_model)
options.set_fn_out(fn_traj)
options.set_timestepper_options(**{'time_start': time_start,
        'time_end': 10.0,
        'time_stepsize': 0.01,
        'time_write_interval': 0.1,
        'time_print_interval': 10})
options.set_shear_flow(flow_dir='x', gradient_dir='y')
options.set_restart(restart)
options.to_file(fn_sim_options)


##Run -------------------------

floripy.run(fn_sim_options)

#Post process---------------------------------
mst = miura.MiuraSheetTrajectory.create(fn_traj, fn_model)
nframes = len(mst)
print('\n')
print('nframes: ', nframes)
for iframe in range(nframes):
    time, ms = mst.get_frame(iframe)
    print(time, math.degrees(ms.beta))
mst.close()
miura.create_xdmf(fn_traj, fn_xmf)
