"""ACT with one causal history token. No progress labels, belief, stage experts or auxiliary losses."""
from collections import deque
import torch
import einops
from torch import nn,Tensor
from lerobot.policies.act.modeling_act import ACT,ACTPolicy
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.pah_act.modeling_pah_act import (
    PAHACT, PAHACTPolicy, PAHACTConfig, HistoryGRU, HistoryStageEstimator,
    _reference_tensor,_current_step,ACTION,OBS_STATE,HISTORY_ACTION,HISTORY_ACTION_IS_PAD
)

class CausalHistory(nn.Module):
    _pool_action_groups=HistoryStageEstimator._pool_action_groups
    def __init__(self,config):
        super().__init__()
        self.config=config
        h=config.progress_hidden_dim
        def project(d):return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h),nn.GELU())
        self.observation_projection=project(config.dim_model)
        self.action_projection=project(config.action_feature.shape[0])
        self.position_embedding=nn.Embedding(config.history_observation_steps,h)
        self.history_gru=HistoryGRU(h,h,config.progress_gru_layers,
                                  config.history_dropout if config.progress_gru_layers>1 else 0.)
    def forward(self,obs,obs_pad,actions,action_pad):
        groups,group_pad=self._pool_action_groups(actions,action_pad)
        tokens=self.observation_projection(obs)*self.config.history_observation_scale
        tokens=torch.cat([tokens[:,:-1]+groups*self.config.history_action_scale,tokens[:,-1:]],1)
        tokens=tokens+self.position_embedding.weight[None].to(tokens)
        # Start afresh on every decision. Skip absent observations and action groups.
        missing=obs_pad[:,:-1] & group_pad
        hidden=tokens.new_zeros(self.config.progress_gru_layers,len(obs),self.config.progress_hidden_dim)
        for j in range(tokens.shape[1]):
            _,candidate=self.history_gru(tokens[:,j:j+1],hidden)
            hidden=candidate if j==tokens.shape[1]-1 else torch.where(missing[:,j][None,:,None],hidden,candidate)
        return hidden[-1]

class HistoryACT(ACT):
    _encode_observations=PAHACT._encode_observations
    _observation_padding=PAHACT._observation_padding
    def __init__(self,config):
        super().__init__(config)
        self.history=CausalHistory(config)
        h=config.progress_hidden_dim
        self.context_projection=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,config.dim_model),nn.GELU())
        self.history_position=nn.Embedding(1,config.dim_model)

    def forward(self,batch):
        # VAE from PAH-ACT uses the current state and the target chunk only.
        if self.config.use_vae and self.training:
            assert ACTION in batch, (
                "Actions must be provided when using the variational objective in training mode."
            )

        reference = _reference_tensor(batch)
        batch_size = reference.shape[0]
        current_state = _current_step(batch[OBS_STATE]) if self.config.robot_state_feature else None

        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size)
            vae_inputs = [cls_embed]
            if current_state is not None:
                vae_inputs.append(self.vae_encoder_robot_state_input_proj(current_state).unsqueeze(1))
            vae_inputs.append(self.vae_encoder_action_input_proj(batch[ACTION]))
            vae_input = torch.cat(vae_inputs, dim=1)

            prefix_is_pad = torch.zeros(
                (batch_size, 2 if current_state is not None else 1),
                dtype=torch.bool,
                device=reference.device,
            )
            key_padding_mask = torch.cat([prefix_is_pad, batch["action_is_pad"]], dim=1)
            cls_token = self.vae_encoder(
                vae_input.permute(1, 0, 2),
                pos_embed=self.vae_encoder_pos_enc.clone().detach().permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]
            latent_parameters = self.vae_encoder_latent_output_proj(cls_token)
            mu = latent_parameters[:, : self.config.latent_dim]
            log_sigma_x2 = latent_parameters[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros(
                batch_size,
                self.config.latent_dim,
                dtype=torch.float32,
                device=reference.device,
            )


        observations,padding,current,positions=self._encode_observations(batch)
        token=self.context_projection(self.history(observations,padding,batch[HISTORY_ACTION],batch[HISTORY_ACTION_IS_PAD]))
        tokens=torch.stack([self.encoder_latent_input_proj(latent_sample),*current,token])
        pos=torch.stack([*self.encoder_1d_feature_pos_embed.weight.unsqueeze(1),*positions,self.history_position.weight])
        memory=self.encoder(tokens,pos_embed=pos)
        zeros=pos.new_zeros(self.config.chunk_size,batch_size,self.config.dim_model)
        out=self.decoder(zeros,memory,encoder_pos_embed=pos,decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1))
        return self.action_head(out.transpose(0,1)),(mu,log_sigma_x2)

class HistoryPolicy(ACTPolicy):
    config_class=PAHACTConfig
    name="act_history"
    def __init__(self,config,**kwargs):
        PreTrainedPolicy.__init__(self,config)
        config.validate_features()
        assert config.observation_delta_indices==[-20,-10,0] and config.history_action_steps==20
        assert config.temporal_ensemble_coeff is None and config.n_action_steps==config.chunk_size==10
        assert not config.progress_use_recursive_prior
        self.model=HistoryACT(config)
        self.reset()

    _remember_observation=PAHACTPolicy._remember_observation
    _build_inference_history_batch=PAHACTPolicy._build_inference_history_batch
    select_action=PAHACTPolicy.select_action
    def reset(self):
        self._action_queue=deque(maxlen=10)
        self._observation_history=deque(maxlen=21)
        self._executed_action_history=deque(maxlen=20)
        self._history_batch_size=None

    def _predict_action_chunk(self,batch):
        prepared=PAHACTPolicy._prepare_batch(self,batch,add_progress_targets=False)
        return self.model(prepared)[0]

    @torch.no_grad()
    def predict_action_chunk(self,batch):
        self.eval()
        self._remember_observation(batch)
        return self._predict_action_chunk(self._build_inference_history_batch(batch))

    def forward(self,batch):
        prepared=PAHACTPolicy._prepare_batch(self,batch,add_progress_targets=False)
        return ACTPolicy.forward(self,prepared)

    def get_optim_params(self):
        base,extra,backbone=[],[],[]
        for k,v in self.model.named_parameters():
            if not v.requires_grad:continue
            if k.startswith("backbone"):backbone.append(v)
            elif k.startswith(("history.","context_projection.")):extra.append(v)
            else:base.append(v)
        return [dict(params=base),dict(params=extra,lr=self.config.optimizer_lr*self.config.new_module_lr_multiplier),
                dict(params=backbone,lr=self.config.optimizer_lr_backbone)]

