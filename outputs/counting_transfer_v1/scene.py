from settings import *
import importlib,numpy as np
from lerobot.envs.robomme import RoboMMEGymEnv
import robomme.env_record_wrapper
import three
def pos(v):return v.pose.p[0].numpy().copy()
def side(seed):return (-1)**(seed%2)
def layout(b):
    if task=='SwingXtimes':objs=[b.target_cube,b.target_right,b.target_left,b.button]
    elif task=='BinFill':objs=[*b.all_cubes,b.board_with_hole,b.button]
    else:objs=[b.cube,b.target,b.button]
    return [pos(x).tolist() for x in objs]
scale=float(os.getenv('SPREAD','1'))
mod=importlib.import_module('robomme.robomme_env.'+task)
button=mod.build_button
def press(env,**kw):
    kw.update(center_xy=(-.255,.10*side(env.seed) if task=='StopCube' else 0),randomize_range=(.008*scale,.008*scale))
    return button(env,**kw)
mod.build_button=press
if task!='StopCube':
    cube=mod.spawn_random_cube
    def spawn(env,**kw):
        half=kw['half_size']
        if task=='SwingXtimes':xy=[-.09,-.044*side(env.seed)]
        else:
            x,y=[(-.18,-.125),(-.07,-.125),(.04,-.125),(-.07,-.26)][len(env.all_cubes)]
            xy=[x,y*side(env.seed)]
        kw.update(region_center=xy,region_half_size=[half+.006*scale,half+.008*scale],random_yaw=False)
        return cube(env,**kw)
    mod.spawn_random_cube=spawn
if task=='SwingXtimes':
    mod.SwingXtimes.configs['easy']=dict(color=1,number_min=3,number_max=3)
    target=mod.spawn_random_target
    def goal(env,**kw):
        y=np.sign(kw['region_center'][1])*.17
        kw.update(region_center=[-.09,y],region_half_size=kw['radius']+.005*scale)
        return target(env,**kw)
    mod.spawn_random_target=goal
if task=='BinFill':
    mod.BinFill.configs['easy']=dict(color=1,spawn_cubes=[4,4],put_in_color=[1,1],put_in_numbers=[3,3])
    board=mod.build_board_with_hole
    def hole(env,**kw):
        off=np.random.default_rng(env.seed).uniform(-.005,.005,2)*scale
        kw.update(position=[-.07+off[0],.11*side(env.seed)+off[1],0],rotation_quat=[1,0,0,0])
        return board(env,**kw)
    mod.build_board_with_hole=hole
def make(seed,sparse=True):
    env=RoboMMEGymEnv(task=task,dataset='val',episode_idx=0,max_steps=limit)
    env._builder.resolve_episode=lambda *a,**kw:(seed,'easy')
    obs,_=env.reset()
    b=env._env.unwrapped
    assert b.seed==seed and three.target(task,b)==three.count(task,env.task_description)==3,env.task_description
    assert len(b.task_list)==stages,(len(b.task_list),stages)
    if task=='BinFill':assert not b.dynamic and len(b.all_cubes)==4,len(b.all_cubes)
    if task=='StopCube':assert b.move_interval==60 and b.steps_press==150
    if sparse:
        sensor=b._get_obs_sensor_data
        cache=[None]
        origin=int(b.elapsed_steps[0])
        def camera(*a,**kw):
            if cache[0] is None or (int(b.elapsed_steps[0])-origin)%10==0:cache[0]=sensor(*a,**kw)
            return cache[0]
        b._get_obs_sensor_data=camera
    return env,b,obs
