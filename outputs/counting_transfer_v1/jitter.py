from train import (PAHACTPolicy,PAHACTConfig,ACTPolicy,ACTConfig,PolicyFeature,FeatureType,S,V,PREVIOUS_PROGRESS_STAGE,PROGRESS_STAGE,PROGRESS_FRACTION)
from pathlib import Path
import numpy as np, torch, time, argparse, json, math, hashlib
from torch.nn.functional import interpolate
from settings import root,stages,ids,task
def pixels(rgb,size):
    x=interpolate(rgb.float()/255,(size,size),mode='bilinear',align_corners=False,antialias=True)
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def train(a):
    dest=root/a.name
    dest.mkdir()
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
    stage=cat('label').long()
    n=len(state)
    t=torch.arange(n,device='cuda')%T
    if a.bins:stage=t*a.bins//T
    pah=a.variant!='act'
    common=dict(device='cuda',use_amp=True,push_to_hub=False,input_features={S:PolicyFeature(FeatureType.STATE,(8,)),**{v:PolicyFeature(FeatureType.VISUAL,(3,a.size,a.size)) for v in V}},
                output_features={'action':PolicyFeature(FeatureType.ACTION,(8,))},chunk_size=10,n_action_steps=10,optimizer_lr=a.lr,optimizer_lr_backbone=a.lr*.1,dropout=.05)
    if pah:
        extra=dict(progress_num_stages=a.bins or stages,progress_prior_weight=a.prior,progress_teacher_prior_dropout=0.,progress_teacher_prior_noise=.02,progress_label_smoothing=.005,new_module_lr_multiplier=2.,history_dropout=.03,history_action_dropout=.02,history_action_noise_std=.06)
        if a.variant=='norecur':extra.update(progress_use_recursive_prior=False)
        if a.variant=='noamb':extra.update(ambiguity_signature_loss_weight=0.,ambiguity_contrast_loss_weight=0.)
        if a.variant=='uniform':extra.update(progress_transition_init='uniform')
        if a.variant=='noaction':extra.update(history_action_scale=0.)
        if a.variant=='noroute':extra.update(stage_expert_scale=0.)
        cfg=PAHACTConfig(**common,**extra)
        model=PAHACTPolicy(cfg)
    else:
        cfg=ACTConfig(**common)
        model=ACTPolicy(cfg)
    if a.variant in ('uniform', 'frozen'):
        theta = model.model.stage_estimator.transition_logits
        if a.variant == 'frozen':
            assert cfg.progress_transition_init == 'ordered'
            theta.requires_grad_(False)
        else:
            assert theta.requires_grad and theta.min() == theta.max()
        initial = theta.detach().cpu().clone()
    model.cuda().train()
    opt=torch.optim.AdamW(model.get_optim_params(),lr=a.lr,weight_decay=cfg.optimizer_weight_decay,fused=True)
    if a.variant in ('uniform', 'frozen'):
        theta = model.model.stage_estimator.transition_logits
        assert any(v is theta for group in opt.param_groups for v in group['params']) == (a.variant == 'uniform')
    rates=[g['lr'] for g in opt.param_groups]
    lengths=torch.tensor([int(d['valid']) for d in data],device='cuda')
    valid=torch.arange(T*10,device='cuda')[None,:]<torch.tensor([int(d['valid']) for d in data],device='cuda')[:,None]
    sm,ss=state.mean(0),state.std(0).clamp_min(.001)
    am,ass=action[valid.flatten()].mean(0),action[valid.flatten()].std(0).clamp_min(.001)
    state=(state-sm)/ss
    action=(action-am)/ass
    draws=np.random.default_rng(a.seed).integers(n,size=(a.steps,a.batch))
    info=dict(vars(a),demo_ids=ids['demo'],task=task,draw_hash=hashlib.sha256(draws.tobytes()).hexdigest(),rates=rates,training="jitter.py")
    print(info,flush=True)
    (dest/'run.json').write_text(json.dumps(info,indent=2))
    ix=torch.from_numpy(draws).cuda()
    obsd=torch.arange(-2,1,device='cuda')
    actd=torch.arange(-20 if pah else 0,10,device='cuda')
    generator=torch.Generator(device='cuda').manual_seed(a.seed+45)
    window=[]; start=time.monotonic()
    for step in range(1,a.steps+1):
        i=ix[step-1]
        offset=t[i]
        lo=i-offset
        oi=i[:,None]+obsd if pah else i
        ai=i[:,None]*10+actd
        mask=(ai<lo[:,None]*10)|(~valid.flatten()[ai.clamp_min(0)])
        batch={'action':action[ai.clamp_min(0)].masked_fill(mask[...,None],0.),'action_is_pad':mask,'index':i*10,'episode_index':i//T,'task_index':torch.zeros_like(i)}
        if pah:
            batch[S+'_is_pad']=oi<lo[:,None]
            oi=oi.maximum(lo[:,None])
            batch[PROGRESS_STAGE]=stage[i]
            batch[PREVIOUS_PROGRESS_STAGE]=stage[(i-1).maximum(lo)]
            batch[PROGRESS_FRACTION]=(10*offset.float())/(lengths[i//T]-1)
        # Identical current-frame perturbations across policies. Augment training inputs only.
        eps=torch.randn((a.batch,3,8),generator=generator,device='cuda')
        eps[:,:,:7]*=.045
        eps[:,:,7]*=.12
        batch[S]=state[oi]+(eps if pah else eps[:,-1])
        for j,v in enumerate(V):
            img=rgb[oi,j]
            gain=torch.rand(a.batch,1,1,1,generator=generator,device='cuda')*.4+.8
            shift=torch.randn(a.batch,3,1,1,generator=generator,device='cuda')*.08
            keep=(torch.rand(a.batch,1,1,1,generator=generator,device='cuda')>.35).float()
            if j==0:keep=torch.where((offset<3)[:,None,None,None],torch.ones_like(keep),keep)
            if pah:gain,shift,keep=gain[:,None],shift[:,None],keep[:,None]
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
            g['lr']=lr*min(1,step/80)*(.06+.94*(.5+.5*math.cos(math.pi*step/a.steps)))
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss,met=model(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),10.,error_if_nonfinite=True)
        opt.step()
        window.append([loss.item(),met['l1_loss'],met.get('progress_stage_accuracy',0),met.get('ambiguity_valid_anchor_fraction',0)])
        if step in (1,20,a.steps) or step%200==0:
            print(step,round(time.monotonic()-start,1),np.mean(window,axis=0),flush=True)
            window=[]
    if a.variant in ('uniform', 'frozen'):
        final = model.model.stage_estimator.transition_logits.detach().cpu()
        assert torch.isfinite(final).all() and torch.equal(initial, final) == (a.variant == 'frozen')
    model.save_pretrained(dest)
    np.savez(dest/'stats.npz',sm=sm.cpu(),ss=ss.cpu(),am=am.cpu(),ass=ass.cpu())
    (dest/'done').write_text(str(step))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('variant',choices=['full','act','norecur','noamb','uniform','frozen','noaction','noroute'])
    for key,default in dict(steps=4000,batch=16,seed=1000,lr=.00005,prior=1.0,bins=0,size=96).items():p.add_argument('--'+key,type=type(default),default=default)
    train(p.parse_args())
