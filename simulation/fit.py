from train import (PAHACTPolicy,PAHACTConfig,ACTPolicy,ACTConfig,PolicyFeature,FeatureType,S,V,PREVIOUS_PROGRESS_STAGE,PROGRESS_STAGE,PROGRESS_FRACTION)
from pathlib import Path
import numpy as np, torch, time, argparse, json, math, hashlib
from torch.nn.functional import interpolate
import os
task=os.environ['TASK']
if task=='PickXtimes':
    root=Path('outputs/pick_mirror_v1')
    ids={'demo':list(range(850000,850032))}
    stages=7
else:
    from settings import root,stages,ids
    assert task=='SwingXtimes'
def pixels(rgb,size):
    x=interpolate(rgb.float()/255,(size,size),mode='bilinear',align_corners=False,antialias=True)
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def train(a):
    dest=Path(__file__).resolve().parent/task/str(a.seed)/a.variant
    if not a.smoke:dest.mkdir(parents=True)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision('high')
    fs=sorted((root/'demo').glob('*.npz'))
    assert [int(f.stem) for f in fs]==ids['demo']
    data=[]
    for f in fs:
        with np.load(f) as z:
            assert len(z['events'])==stages and len(z['action'])==len(z['state'])*10 and z['valid']==z['events'][-1]
            data.append(dict(z))
    T=len(data[0]['state'])
    assert all(len(d['state'])==T for d in data)
    cat=lambda k: torch.from_numpy(np.concatenate([z[k] for z in data])).cuda()
    rgb=cat('rgb').permute(0,1,4,2,3).reshape(-1,3,256,256)
    rgb=torch.cat([pixels(x,a.size) for x in rgb.split(64)]).view(-1,2,3,a.size,a.size)
    state=cat('state').float()
    action=cat('action').float()
    n=len(state)
    t=torch.arange(n,device='cuda')%T
    hist=a.variant=='history'
    common=dict(device='cuda',use_amp=True,push_to_hub=False,input_features={S:PolicyFeature(FeatureType.STATE,(8,)),**{v:PolicyFeature(FeatureType.VISUAL,(3,a.size,a.size)) for v in V}},
                output_features={'action':PolicyFeature(FeatureType.ACTION,(8,))},n_action_steps=10)
    if hist:
        from history import HistoryPolicy
        cfg=PAHACTConfig(**common,chunk_size=10,optimizer_lr=5e-5,optimizer_lr_backbone=5e-6,dropout=.05,
            progress_use_recursive_prior=False,new_module_lr_multiplier=2.,history_dropout=.03,
            history_action_dropout=.02,history_action_noise_std=.06)
        model=HistoryPolicy(cfg).cuda().train()
        opt=torch.optim.AdamW(model.get_optim_params(),lr=cfg.optimizer_lr,weight_decay=cfg.optimizer_weight_decay,fused=True)
    else:
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy,DiffusionConfig
        cfg=DiffusionConfig(**common,n_obs_steps=2,horizon=16,crop_shape=None,
            noise_scheduler_type='DDIM',num_train_timesteps=100,num_inference_steps=10,
            do_mask_loss_for_padding=True)
        model=DiffusionPolicy(cfg).cuda().train()
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.optimizer_lr,betas=cfg.optimizer_betas,eps=cfg.optimizer_eps,weight_decay=cfg.optimizer_weight_decay,fused=True)
    rates=[g['lr'] for g in opt.param_groups]
    lengths=torch.tensor([int(d['valid']) for d in data],device='cuda')
    valid=torch.arange(T*10,device='cuda')[None,:]<torch.tensor([int(d['valid']) for d in data],device='cuda')[:,None]
    sm,ss=state.mean(0),state.std(0).clamp_min(.001)
    am,ass=action[valid.flatten()].mean(0),action[valid.flatten()].std(0).clamp_min(.001)
    aug_std=ss
    if not hist:
        def ranges(x):
            low,high=x.amin(0),x.amax(0)
            return (low+high)/2,((high-low)/2).clamp_min(.001)
        sm,ss=ranges(state)
        am,ass=ranges(action[valid.flatten()])
    state=(state-sm)/ss
    action=(action-am)/ass
    draws=np.random.default_rng(a.seed).integers(n,size=(a.steps,a.batch))
    info=dict(vars(a),demo_ids=ids['demo'],task=task,draw_hash=hashlib.sha256(draws.tobytes()).hexdigest(),rates=rates,training="fit.py",obs_steps=[-20,-10,0] if hist else [-10,0],action_offsets=[-20,9] if hist else [-1,14])
    print(info,flush=True)
    if not a.smoke:(dest/'run.json').write_text(json.dumps(info,indent=2))
    ix=torch.from_numpy(draws).cuda()
    obsd=torch.arange(-2 if hist else -1,1,device='cuda')
    actd=torch.arange(-20 if hist else -1,10 if hist else 15,device='cuda')
    generator=torch.Generator(device='cuda').manual_seed(a.seed+45)
    window=[]; start=time.monotonic()
    for step in range(1,a.steps+1):
        i=ix[step-1]
        offset=t[i]
        lo=i-offset
        oi=i[:,None]+obsd
        ai=i[:,None]*10+actd
        first=lo[:,None]*10
        last=first+lengths[i//T,None]-1
        mask=(ai<first)|(ai>last)
        target=action[ai.maximum(first).minimum(last)]
        batch={'action':target.masked_fill(mask[...,None],0.) if hist else target,'action_is_pad':mask}
        if hist:batch[S+'_is_pad']=oi<lo[:,None]
        oi=oi.maximum(lo[:,None])
        # Identical current-frame perturbations across policies. Augment training inputs only.
        eps=torch.randn((a.batch,3,8),generator=generator,device='cuda')
        eps[:,:,:7]*=.045
        eps[:,:,7]*=.12
        batch[S]=state[oi]+(eps if hist else eps[:,-2:]*(aug_std/ss))
        for j,v in enumerate(V):
            img=rgb[oi,j]
            gain=torch.rand(a.batch,1,1,1,generator=generator,device='cuda')*.4+.8
            shift=torch.randn(a.batch,3,1,1,generator=generator,device='cuda')*.08
            keep=(torch.rand(a.batch,1,1,1,generator=generator,device='cuda')>.35).float()
            if j==0:keep=torch.where((offset<3)[:,None,None,None],torch.ones_like(keep),keep)
            gain,shift,keep=gain[:,None],shift[:,None],keep[:,None]
            # Per-example image translation shared by history, replicated boundaries
            jitter=torch.randint(-3,4,(a.batch,2),device='cuda',generator=generator)
            loc=torch.arange(a.size,device='cuda')[None,:]
            x=(loc+jitter[:,0:1]).clamp(0,a.size-1)
            y=(loc+jitter[:,1:2]).clamp(0,a.size-1)
            at=(y[:,:,None]*a.size+x[:,None,:]).flatten(1)
            flat=img.reshape(a.batch,-1,a.size*a.size)
            img=flat.gather(2,at[:,None].expand_as(flat)).reshape_as(img)
            batch[v]=(img*gain+shift)*keep
        for g,lr in zip(opt.param_groups,rates):
            g['lr']=lr*min(1,step/(80 if hist else cfg.scheduler_warmup_steps))*(.06+.94*(.5+.5*math.cos(math.pi*step/a.steps)))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss,met=model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
        if step==1:
            unused=[k for k,v in model.named_parameters() if v.requires_grad and v.grad is None]
            print('params',sum(v.numel() for v in model.parameters()),'unused',unused[:5])
            assert not unused
        opt.step()
        window.append([loss.item(),met['l1_loss'] if met else 0])
        if step in (1,20,a.steps) or step%200==0:
            print(step,round(time.monotonic()-start,1),np.mean(window,axis=0),flush=True)
            window=[]
    print('peak GB',torch.cuda.max_memory_allocated()/1e9)
    if a.smoke:return
    model.save_pretrained(dest)
    np.savez(dest/'stats.npz',sm=sm.cpu(),ss=ss.cpu(),am=am.cpu(),ass=ass.cpu())
    (dest/'done').write_text(str(step))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('variant',choices=['history','dp'])
    p.add_argument('--smoke',action='store_true')
    for key,default in dict(steps=4000,batch=16,seed=1000,size=96).items():p.add_argument('--'+key,type=type(default),default=default)
    train(p.parse_args())


