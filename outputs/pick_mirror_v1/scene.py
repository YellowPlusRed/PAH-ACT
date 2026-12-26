import importlib, numpy as np, torch, os
from lerobot.envs.robomme import RoboMMEGymEnv
import robomme.env_record_wrapper
mod=importlib.import_module('robomme.robomme_env.PickXtimes')
mod.PickXtimes.configs['easy']=dict(color=1,number_min=3,number_max=3)
cube,goal,button=mod.spawn_random_cube,mod.spawn_random_target,mod.build_button
scale=float(os.getenv('SPREAD',1))
def spawn(env,**kw):
    kw.update(region_center=[-.09,-.105*(-1)**(env.seed%2)],region_half_size=[kw['half_size']+.008*scale,kw['half_size']+.012*scale],random_yaw=False)
    return cube(env,**kw)
def target(env,**kw):
    kw.update(region_center=[-.09,.095*(-1)**(env.seed%2)],region_half_size=kw['radius']+.005*scale)
    return goal(env,**kw)
def press(env,**kw):
    kw.update(center_xy=(-.255,0),randomize_range=(.008*scale,.008*scale))
    return button(env,**kw)
mod.spawn_random_cube,mod.spawn_random_target,mod.build_button=spawn,target,press
def make(seed,limit=400):
    env=RoboMMEGymEnv(task='PickXtimes',dataset='val',episode_idx=0,max_steps=limit)
    env._builder.resolve_episode=lambda *a,**kw:(seed,'easy')
    obs,_=env.reset()
    b=env._env.unwrapped
    assert len(b.task_list)==7 and b.seed==seed
    sensor=b._get_obs_sensor_data
    cache=[None]
    origin=int(b.elapsed_steps[0])
    def camera(*a,**kw):
        if cache[0] is None or ((int(b.elapsed_steps[0])-origin)%10==0):
            cache[0]=sensor(*a,**kw)
        return cache[0]
    b._get_obs_sensor_data=camera
    return env,b,obs
if __name__=='__main__':
    env,b,o=make(850000)
    print(b.seed,env.task_description,o['agent_pos'],b.cube_half_size,b.target_cube.pose,b.target.pose,b.button.pose,type(b.cap_link),b.agent.tcp.pose)
    robot=b.agent.robot._objs[0]
    print([(l.index,l.name) for l in robot.links])
    model=robot.create_pinocchio_model()
    print(dir(model))
    env.close()
