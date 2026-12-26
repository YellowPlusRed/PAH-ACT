from scene import *
import sapien,sys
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

    c=pos(b.button)[:2]
    def pickup(x):
        move(x,.023,17,1)
        move(x,.023,3,1)
        move(x,.023,10,-1)
        move(x,.135,20,-1)
    if task=='SwingXtimes':
        x=pos(b.target_cube)[:2]
        move(x,.12,30,1)
        pickup(x)
        for j in range(3):
            for obj in [b.target_right,b.target_left]:
                y=pos(obj)[:2]
                move(y,.091,26,-1)
                move(y,.091,4,-1)
        move(y,.024,17,-1)
        move(y,.024,3,-1)
        move(y,.024,10,1)
        move(y,.13,10,1)
        move(c,.12,30,-1)
    elif task=='BinFill':
        y=pos(b.board_with_hole)[:2]
        for i in range(3):
            x=pos(b.all_cubes[i])[:2]
            move(x,.135,30,1)
            pickup(x)
            move(y,.135,30,-1)
            move(y,.10,10,-1)
            move(y,.10,10,1)
            move(y,.155,10,1)
        move(c,.12,30,-1)
    else:
        move(c,.125,50,-1)
        move(c,.125,80,-1)
    move(c,.021,22 if task=='StopCube' else 17,-1)
    move(c,.021,20,-1)
    return np.array(actions,dtype=np.float32)
def run(seed,mode):
    check=mode=='verify'
    env,b,obs=make(seed,not check)
    try:
        coords=layout(b)
        if mode=='probe':print(seed,env.task_description,coords,flush=True)
        actions=plan(b)
        states=[];labels=[];imgs=[];events=[]
        for i,a in enumerate(actions):
            if i%10==0:
                imgs.append(np.stack(list(obs['pixels'].values())))
                states.append(obs['agent_pos'].copy())
                labels.append(int(b.timestep))
                if mode=='probe':print(i,labels[-1],np.rint(pos(b.agent.tcp)*1000).astype(int),round(float(obs['agent_pos'][-1]),3),flush=True)
            obs,_,term,trunc,info=env.step(a.copy())
            if int(b.timestep)>len(events):events.append(i+1)
            assert info['status']!='error'
            if term or trunc or info['is_success']:break
        print(mode,seed,info['status'],i+1,events,'stop',getattr(b,'stop_timestep',None),flush=True)
        if mode=='probe':return
        assert info['is_success'] and len(events)==stages and set(labels)==set(range(stages))
        dest=root/'demo'/f'{seed}.npz'
        data=dict(state=states,label=labels,rgb=imgs,action=actions[:10*len(states)],valid=i+1,events=events,layout=coords)
        if check:
            with np.load(dest) as z:
                for key,val in data.items():assert np.array_equal(z[key],val),key
            print('VERIFIED',seed,flush=True)
        else:
            assert not dest.exists()
            np.savez(dest,**data)
    finally:env.close()
if __name__=='__main__':
    mode=sys.argv[1]
    seeds=ids['demo'][:2] if mode!='demo' else ids['demo'][int(sys.argv[2])::int(sys.argv[3])]
    for seed in seeds:
        if mode=='demo' and (root/'demo'/f'{seed}.npz').exists():continue
        run(seed,mode)
