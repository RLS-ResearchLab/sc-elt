"""DiT and Looped-DiT (stage 2) with adaLN-Zero conditioning, plus the REPA head."""

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import (
    MLP,
    AttentionConfig,
    build_1d_sincos_pos_embed,
    build_2d_sincos_pos_embed,
    build_attention,
)

# ============================================================
# DiT Block Utilities and Helpers
# ============================================================

# Config

@dataclass
class DiTConfig:
    latent_dim: int
    hidden_size: int  # d_model
    depth: int
    num_heads: int
    mlp_ratio: float
    grid_h: int
    grid_w: int
    num_classes: Optional[int] = None
    cfg_dropout: float = 0.1
    dropout: float = 0.01

    # learn_sigma is read from cfg["diffusion"]["learn_sigma"] in build_dit.
    # in_channels and out_channels are derived inside DiT from latent_dim
    # and learn_sigma.

@dataclass
class LoopedDiTConfig:
    dit_config: DiTConfig
    loop_steps: int = 1


# Components -- signatures only, fill in forward() one at a time

class TimestepEmbedder(nn.Module):
    def __init__(self, cfg: DiTConfig,num_timesteps:int):
        super().__init__()
        positions = torch.arange(num_timesteps,dtype=torch.long)
        embedding_cache = build_1d_sincos_pos_embed(dim=cfg.hidden_size,positions=positions)
        self.register_buffer("embedding_cache",embedding_cache)
        mlp_hidden_dim = int(cfg.hidden_size*cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size,mlp_hidden_dim),
            nn.SiLU(),
            nn.Linear(mlp_hidden_dim,cfg.hidden_size)
        )

    def timestep_embedding(self,t:torch.Tensor)->torch.Tensor:
        emb = self.embedding_cache[t]
        return emb
    
    def forward(self, t):
        return self.mlp(self.embedding_cache[t])


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes: int, hidden_size: int, cfg_dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(num_classes+1,hidden_size)
        self.cfg_dropout = cfg_dropout
        self.null_index = num_classes
    def forward(self, y):
        if self.training and self.cfg_dropout > 0:
            drop_mask = torch.rand(y.shape[0], device=y.device) < self.cfg_dropout
            y = torch.where(drop_mask, self.null_index, y)
        return self.embedding(y)

class AdaLNModulation(nn.Module):
    def __init__(self, cfg: DiTConfig, num_modulations: int):
        super().__init__()
        self.num_modulations = num_modulations
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cfg.hidden_size,int(cfg.hidden_size*num_modulations))
        )
         # AdaLN-Zero initialization
        nn.init.constant_(self.mlp[-1].weight,0)
        nn.init.constant_(self.mlp[-1].bias,0)

    def forward(self, c:torch.Tensor)->torch.Tensor:
        return self.mlp(c)

class AdaLN(nn.Module):
    def __init__(self, cfg: DiTConfig):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.hidden_size,elementwise_affine=False)

    def forward(self, x:torch.Tensor, shift:torch.Tensor, scale:torch.Tensor):
        x = self.norm(x)
        x = x*(1+scale.unsqueeze(1))
        x = x + shift.unsqueeze(1)
        return x
    
class DiTBlock(nn.Module):
    def __init__(self, cfg: DiTConfig,attn_cfg:AttentionConfig):
        super().__init__()
        self.attn = build_attention(attn_cfg)
        self.mlp = MLP(in_dim=cfg.hidden_size,mlp_ratio=cfg.mlp_ratio,dropout=cfg.dropout,out_dim=cfg.hidden_size)
        self.adaLN_attn = AdaLN(cfg)
        self.adaLN_mlp = AdaLN(cfg)
        self.modulation = AdaLNModulation(cfg,num_modulations=6)

    def forward(self, x:torch.Tensor, c:torch.Tensor):
        modulations = self.modulation(c)
        shift_mha,scale_mha,gate_mha,shift_mlp,scale_mlp,gate_mlp = torch.chunk(modulations,6,dim=-1)
        h = self.adaLN_attn(x,shift_mha,scale_mha)
        h = self.attn(h)
        x = x+gate_mha.unsqueeze(1)*h
        h = self.adaLN_mlp(x,shift_mlp,scale_mlp)
        h = self.mlp(h)
        x = x + gate_mlp.unsqueeze(1)*h
        return x
    
class DitBackbone(nn.Module):
    def __init__(self,cfg:DiTConfig,attn_cfg:AttentionConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList(DiTBlock(cfg=cfg,attn_cfg=attn_cfg)
                                 for _ in range(cfg.depth))
    def forward(self,x:torch.Tensor,c:torch.Tensor)->torch.Tensor:
        for blk in self.blocks:
            x = blk(x,c)
        return x
    
class FinalLayer(nn.Module):
    def __init__(self, cfg: DiTConfig, out_channels: int):
        super().__init__()
        self.modulation = AdaLNModulation(cfg,num_modulations=2)
        self.norm = AdaLN(cfg)
        self.linear = nn.Linear(cfg.hidden_size,out_channels)

          # Final zero initialization
        nn.init.constant_(self.linear.weight,0)
        nn.init.constant_(self.linear.bias,0)

    def forward(self, x:torch.Tensor, c:torch.Tensor):
        shift, scale = torch.chunk(self.modulation(c),2,dim=-1)
        x = self.norm(x,shift,scale)
        x = self.linear(x)

        return x

# DiT

class DiTBase(nn.Module):
    def __init__(self,cfg:DiTConfig,attn_cfg:AttentionConfig,num_timesteps:int,learn_sigma:bool):
        super().__init__()
        self.cfg  = cfg
        if attn_cfg.attention_type == "mha":
            self.pos_embed = build_2d_sincos_pos_embed(d_model=cfg.hidden_size,grid_h=cfg.grid_h,grid_w=cfg.grid_w)
            self.register_buffer("pos_embed",self.pos_embed.unsqueeze(0),persistent=False)
        else:
            self.pos_embed = None
        self.num_timesteps = num_timesteps
        self.learn_sigma = learn_sigma
        self.in_channels = cfg.latent_dim
        self.out_channels = cfg.latent_dim*(2 if learn_sigma  else 1)
        self.effective_num_classes = cfg.num_classes if  cfg.num_classes is not None else 1
        self.x_embedder = nn.Linear(cfg.latent_dim,cfg.hidden_size)
        self.t_embedder = TimestepEmbedder(cfg,num_timesteps)
        self.y_embedder = LabelEmbedder(self.effective_num_classes,cfg.hidden_size,cfg.cfg_dropout)
        self.backbone = DitBackbone(cfg=cfg,attn_cfg=attn_cfg)
        self.final_layer = FinalLayer(cfg,self.out_channels)

    def forward_features(self,z,t,y=None):
        x = self.x_embedder(z)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        c = self._build_condition(z,t,y)
        x = self.forward_backbone(x,c)
        return x,c
    
    def forward_backbone(self, x:torch.Tensor, c:torch.Tensor):
        return self.backbone(x, c)
    
    def _build_condition(self,z,t,y):
        t_emb = self.t_embedder(t)
        if y is None:
            y = torch.full((z.shape[0],),self.effective_num_classes,device=z.device,dtype=torch.long)  #null token index
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb
        return c

    def forward(self,z:torch.Tensor,t,y = None):
        x,c = self.forward_features(z,t,y)
        x = self.final_layer(x,c)
        if self.learn_sigma:
            eps,v = torch.chunk(x,2,dim=-1)
            return eps,v
        return x
    
class DiT(DiTBase):
    pass 

class LoopedDiT(DiTBase):
    def __init__(self,cfg:LoopedDiTConfig,attn_cfg:AttentionConfig,num_timesteps:int,learn_sigma:bool):
        super().__init__(cfg.dit_config,attn_cfg,num_timesteps,learn_sigma)
        self.loop_cfg = cfg
    def forward_looped(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        record: None | int | list[int] | Literal["all"] = None,
    ):
            history = {}
            if record is None:
                for l in range(self.loop_cfg.loop_steps):
                    x = self.backbone(x,c)
            elif isinstance(record,int):
                for  l in range(self.loop_cfg.loop_steps):
                    x = self.backbone(x,c)
                    if  l+1 == record:
                        history[l+1] = x
            elif isinstance(record,list):
                for l in range(self.loop_cfg.loop_steps):
                    x = self.backbone(x,c)
                    if l+1 in record:
                        history[l+1] = x
            elif record == "all" :
                for l in range(self.loop_cfg.loop_steps):
                    x = self.backbone(x,c)
                    history[l+1] = x
            else:
                raise ValueError(f"Invalid record value: {record!r}, expected None, int, list[int], or 'all'")
            return x,history

    def forward_features(self,z,t,y=None,record = None):
        x = self.x_embedder(z)
        if self.pos_embed is  not None:
            x = x + self.pos_embed
        c = self._build_condition(z,t,y)
        x,history = self.forward_looped(x,c,record)
        return x,c,history
    
    def forward_elastic(self,z,t,y=None,inference_loops:int=2):
        x = self.x_embedder(z)
        if self.pos_embed is  not None:
            x = x + self.pos_embed
        c = self._build_condition(z,t,y)
        for _ in range(inference_loops):
            x = self.backbone(x,c)
        x =  self.final_layer(x,c)
        if self.learn_sigma:
            eps,v = torch.chunk(x,2,dim=-1)
            return eps,v
        return  x
    
    def forward(self, z, t, y=None, record=None):
        x, c, history = self.forward_features(z, t, y, record)
        x = self.final_layer(x, c)
        if self.learn_sigma:
            eps, v = torch.chunk(x, 2, dim=-1)
            out = (eps, v)
        else:
            out = x
        if record is None:
            return out           
        return out,c, history
        
# REPA
class REPA(nn.Module):
    def  __init__(self,dit_dim:int,repr_dim:int):
        super().__init__()
        self.proj = nn.Linear(dit_dim,repr_dim)

    def forward(self,dit_features,target_features):
        z = self.proj(dit_features)
        z = F.normalize(z,dim=-1)
        target_features = F.normalize(target_features,dim=-1)
        loss = 1-(z*target_features).sum(-1).mean()
        return loss
    
#  Dit Factory

#1.Vanilla Dit

def build_dit(cfg):

    variant = cfg["model"]["variant"]
    dit_model_cfg = cfg["model"]["dit"]

    if variant not in DIT_CONFIGS:
        raise ValueError(
            f"Unknown DiT variant {variant}. "
            f"Available: {list(DIT_CONFIGS.keys())}"
        )

    variant_cfg = DIT_CONFIGS[variant]

    dit_cfg = DiTConfig(
        latent_dim=dit_model_cfg["latent_dim"],
        hidden_size=variant_cfg["hidden_size"],
        depth=variant_cfg["depth"],
        num_heads=variant_cfg["num_heads"],
        mlp_ratio=dit_model_cfg["mlp_ratio"],
        grid_h=dit_model_cfg["grid_h"],
        grid_w=dit_model_cfg["grid_w"],
        num_classes=dit_model_cfg["num_classes"],
        cfg_dropout=dit_model_cfg["cfg_dropout"],
        dropout=dit_model_cfg["dropout"],
    )

    attn_cfg = AttentionConfig(
        d_model=dit_cfg.hidden_size,
        n_heads=dit_cfg.num_heads,
        attention_type=cfg["model"]["attention"]["type"],
        dropout=dit_cfg.dropout,
        bias=True,
        grid_h=dit_cfg.grid_h,
        grid_w=dit_cfg.grid_w,
    )

    return DiT(
        dit_cfg,
        attn_cfg,
        num_timesteps=cfg["diffusion"]["timestep"],
        learn_sigma=cfg["diffusion"]["learn_sigma"],
    )

# 2. Looped Dit

def build_looped_dit(cfg):

    variant = cfg["model"]["variant"]
    dit_model_cfg = cfg["model"]["dit"]

    if variant not in LOOPED_DIT_CONFIGS:
        raise ValueError(
            f"Unknown Looped DiT variant {variant}"
        )

    variant_cfg = LOOPED_DIT_CONFIGS[variant]

    dit_cfg = DiTConfig(
        latent_dim=dit_model_cfg["latent_dim"],
        hidden_size=variant_cfg["hidden_size"],
        depth=variant_cfg["depth"],
        num_heads=variant_cfg["num_heads"],
        mlp_ratio=dit_model_cfg["mlp_ratio"],
        grid_h=dit_model_cfg["grid_h"],
        grid_w=dit_model_cfg["grid_w"],
        num_classes=dit_model_cfg["num_classes"],
        cfg_dropout=dit_model_cfg["cfg_dropout"],
        dropout=dit_model_cfg["dropout"],
    )

    loop_cfg = LoopedDiTConfig(
        dit_config=dit_cfg,
        loop_steps=variant_cfg["loop_steps"],
    )

    attn_cfg = AttentionConfig(
        d_model=dit_cfg.hidden_size,
        n_heads=dit_cfg.num_heads,
        attention_type=cfg["model"]["attention"]["type"],
        dropout=dit_cfg.dropout,
        bias=True,
        grid_h=dit_cfg.grid_h,
        grid_w=dit_cfg.grid_w,
    )

    return LoopedDiT(
        loop_cfg,
        attn_cfg,
        num_timesteps=cfg["diffusion"]["timestep"],
        learn_sigma=cfg["diffusion"]["learn_sigma"],
    )
     
DIT_CONFIGS = {
    # Small models (debugging / experiments)
    "DiT-Tiny": {
        "hidden_size": 192,
        "depth": 6,
        "num_heads": 3,
    },

    "DiT-S": {
        "hidden_size": 384,
        "depth": 12,
        "num_heads": 6,
    },


    # Original DiT paper scale

    "DiT-B": {
        "hidden_size": 768,
        "depth": 12,
        "num_heads": 12,
    },

    "DiT-L": {
        "hidden_size": 1024,
        "depth": 24,
        "num_heads": 16,
    },

    "DiT-XL": {
        "hidden_size": 1152,
        "depth": 28,
        "num_heads": 16,
    },


    # Large research scale

    "DiT-XXL": {
        "hidden_size": 1536,
        "depth": 48,
        "num_heads": 24,
    },


    "DiT-H": {
        "hidden_size": 1792,
        "depth": 48,
        "num_heads": 28,
    },


    "DiT-G": {
        "hidden_size": 2048,
        "depth": 48,
        "num_heads": 32,
    },


    # Extreme scale (LLM-like)
    "DiT-3B": {
        "hidden_size": 2560,
        "depth": 48,
        "num_heads": 40,
    },


    "DiT-7B": {
        "hidden_size": 4096,
        "depth": 32,
        "num_heads": 32,
    },

}
# Vanilla looped  Dit
LOOPED_DIT_CONFIGS = {
    # Small models
    "Looped-DiT-Tiny": {
        "hidden_size": 192,
        "depth": 6,
        "num_heads": 3,
        "loop_steps": 4,
    },


    "Looped-DiT-S": {
        "hidden_size": 384,
        "depth": 12,
        "num_heads": 6,
        "loop_steps": 4,
    },


    # Original DiT paper scale
    "Looped-DiT-B": {
        "hidden_size": 768,
        "depth": 12,
        "num_heads": 12,
        "loop_steps": 4,
    },


    "Looped-DiT-L": {
        "hidden_size": 1024,
        "depth": 24,
        "num_heads": 16,
        "loop_steps": 4,
    },


    "Looped-DiT-XL": {
        "hidden_size": 1152,
        "depth": 28,
        "num_heads": 16,
        "loop_steps": 4,
    },


    # Large research scale
    "Looped-DiT-XXL": {
        "hidden_size": 1536,
        "depth": 48,
        "num_heads": 24,
        "loop_steps": 4,
    },


    "Looped-DiT-H": {
        "hidden_size": 1792,
        "depth": 48,
        "num_heads": 28,
        "loop_steps": 4,
    },


    "Looped-DiT-G": {
        "hidden_size": 2048,
        "depth": 48,
        "num_heads": 32,
        "loop_steps": 4,
    },


    # Extreme scale
    "Looped-DiT-3B": {
        "hidden_size": 2560,
        "depth": 48,
        "num_heads": 40,
        "loop_steps": 4,
    },


    "Looped-DiT-7B": {
        "hidden_size": 4096,
        "depth": 32,
        "num_heads": 32,
        "loop_steps": 4,
    },
}
