import os,json,sys,torch,numpy as np
from pathlib import Path
import scene
task=os.environ['TASK']
campaign=Path(__file__).resolve().parent
train_seed=int(os.environ['TRAIN_SEED'])
out=campaign/task/str(train_seed)
layouts=json.loads((campaign/'layouts.json').read_text())
assert task in ('SwingXtimes','PickXtimes') and train_seed in (1000,1001,1002,1003)
if task=='PickXtimes':
    root=Path('outputs/pick_mirror_v1')
    limit,stages=400,7
    ids={'test':list(range(870000,870024))}
    def get_layout(b):return [xyz(v).tolist() for v in (b.target_cube,b.target,b.button)]
    names=['jfull','jact','minus_prior','minus_action']
else:
    from settings import root,stages,limit,ids
    from scene import layout as get_layout
    names=['pah','act','norecur','noaction']
make=scene.make
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.pah_act.modeling_pah_act import PAHACTPolicy
from torch.nn.functional import interpolate

def pixels(rgb,size):
    x=interpolate(rgb.float()/255,(size,size),mode='bilinear',align_corners=False,antialias=True)
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]

def xyz(obj):return obj.pose.p[0].numpy().copy()
@torch.inference_mode()
def evaluate(name,items):
    folder=out/name
    replay=False
    opts=json.loads((folder/'run.json').read_text()) if not replay else {}
    assert opts['seed']==train_seed and opts['variant']==name
    assert replay or (folder/'done').read_text()==str(opts['steps'])
    if not replay:
        cls=ACTPolicy if opts['variant']=='act' else PAHACTPolicy
        model=cls.from_pretrained(folder).cuda().eval()
        assert model.config.chunk_size==model.config.n_action_steps==10
        with np.load(folder/'stats.npz') as stats:sm,ss,am,ass=[torch.from_numpy(stats[k]).cuda() for k in ('sm','ss','am','ass')]
    for scale,seed in items:
        scene.scale=scale
        split='x'+str(scale)
        dest=out/name/split
        dest.mkdir(parents=True,exist_ok=True)
        f=dest/f'{seed}.json'
        if f.exists():continue
        env,b,obs=make(seed)
        try:
            if not replay:model.reset()
            else:
                cache=b._get_obs_sensor_data()
                b._get_obs_sensor_data=lambda *a,**kw:cache
            states=[];actions=[];belief=[];progress=[];trace=[];events=[]
            layout=get_layout(b)
            assert layout==layouts[f'{task}_{scale}_{seed}']
            for i in range(limit):
                if not replay and i%10==0:
                    im=np.stack(list(obs['pixels'].values()))
                    rgb=pixels(torch.from_numpy(im).cuda().permute(0,3,1,2),opts['size'])
                if not replay:batch={'observation.state':(torch.tensor(obs['agent_pos'],device='cuda')[None]-sm)/ss,
                       'observation.images.camera1':rgb[:1],'observation.images.camera2':rgb[1:]}
                states.append(obs['agent_pos'].copy())
                trace.append(np.r_[xyz(b.agent.tcp),np.array(get_layout(b)).flatten()])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    a=commands[i] if replay else (model.select_action(batch)[0].float()*ass+am).cpu().numpy()
                if not replay and cls==PAHACTPolicy and i%10==0:
                    belief.append(model.model.last_progress_info['belief'][0].float().cpu().numpy())
                actions.append(a.copy())
                assert np.isfinite(a).all()
                obs,_,term,trunc,info=env.step(a.copy())
                progress.append(int(b.timestep))
                if progress[-1]>len(events):events.append(i+1)
                assert info['status']!='error'
                if term or trunc or info['is_success']:break
            done=bool(info['is_success'])
            assert not done or len(events)==stages
            r=dict(task=task,stop_timestep=getattr(b,"stop_timestep",None),name=name,seed=seed,split=split,spread=scale,layout=layout,goal=env.task_description,steps=i+1,status='timeout' if info['status']=='ongoing' else info['status'],success=done,events=events,completed=len(events),
                   stages=np.argmax(belief,axis=1).tolist() if belief else [])
            r['training_seed']=train_seed
            print(scale,seed,r['status'],events,''.join(map(str,r['stages'])),flush=True)
            np.savez_compressed(f.with_suffix('.npz'),state=states,action=actions,belief=belief,progress=progress,trace=trace)
            f.with_suffix('.tmp').write_text(json.dumps(r))
            f.with_suffix('.tmp').replace(f)
        finally:env.close()

if __name__=='__main__':
    torch.manual_seed(1000)
    idx,n=map(int,sys.argv[1:3])
    seeds=json.loads((campaign/'seeds.json').read_text())[task]
    assert len(seeds)==len(set(seeds))==50 and seeds[:24]==ids['test']
    items=[(k,i) for k in (5,) for i in seeds]
    evaluate(sys.argv[3],items[idx::n])
    print('COMPLETED',task,train_seed,idx)
