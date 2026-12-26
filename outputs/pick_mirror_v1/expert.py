from scene import *
import sapien, sys, json
from pathlib import Path
out=Path(__file__).resolve().parent
def pos(obj):
    return obj.pose.p[0].numpy().copy()
def plan(b):
    robot=b.agent.robot._objs[0]
    pin=robot.create_pinocchio_model()
    start=robot.qpos.copy()
    q=start.copy()
    def ik(xy,z):
        p=np.r_[xy,z]-robot.pose.p
        sol,ok,err=pin.compute_inverse_kinematics(10,sapien.Pose(p,[0,1,0,0]),initial_qpos=start,active_qmask=np.array([1]*7+[0,0]),eps=1e-5,max_iterations=500)
        assert ok,(p,err)
        return sol
    actions=[]
    def move(xy,z,n,grip):
        nonlocal q
        dest=ik(xy,z)
        for u in np.linspace(0,1,n+1)[1:]:
            a=u*u*(3-2*u)
            actions.append(np.r_[(q*(1-a)+dest*a)[:7],float(grip)])
        q=dest
    x,y,c=[pos(obj)[:2] for obj in (b.target_cube,b.target,b.button)]
    move(x,.12,30,1)
    move(x,.023,17,1)
    move(x,.023,3,1)
    for i in range(3):
        if i:x=y
        move(x,.023,10,-1)
        move(x,.135,20,-1)
        if not i:move(y,.135,20,-1)
        move(y,.023,17,-1)
        move(y,.023,3,-1)
        move(y,.023,10,1)
        move(y,.100,10,1)
        if i<2:move(y,.023,10,1)
    move(c,.12,20,-1)
    move(c,.021,17,-1)
    move(c,.021,13,-1)
    return np.array(actions,dtype=np.float32)
def run(seed,save=False):
    env,b,obs=make(seed)
    try:
        actions=plan(b)
        states=[]; labels=[]; imgs=[]; events=[]
        layout=[pos(v).tolist() for v in (b.target_cube,b.target,b.button)]
        for i,a in enumerate(actions):
            if i%10==0:
                imgs.append(np.stack(list(obs['pixels'].values())))
                states.append(obs['agent_pos'].copy())
                labels.append(int(b.timestep))
                if not save:print(i,labels[-1],np.round(pos(b.agent.tcp),3),np.round(pos(b.target_cube),3),round(float(obs['agent_pos'][-1]),3),flush=True)
            obs,_,term,trunc,info=env.step(a.copy())
            if int(b.timestep)>len(events):events.append(i+1)
            if term or trunc or info['is_success']:break
        print('DEMO',seed,info['status'],i+1,events,flush=True)
        if save and info['is_success']:
            length=10*len(states)
            assert set(labels)==set(range(7))
            np.savez(out/'demo'/f'{seed}.npz',state=states,label=labels,rgb=imgs,action=actions[:length],valid=i+1,events=events,layout=layout)
        return info['is_success']
    finally:env.close()
if __name__=='__main__':
    for s in sys.argv[1:]:run(int(s),len(sys.argv)>2)
