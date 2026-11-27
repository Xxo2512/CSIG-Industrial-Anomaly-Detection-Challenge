"""INP-Former competition adapter, retaining the upstream model and loss design.

Architecture/loss adapted from https://github.com/luow23/INP-Former (MIT).
The upstream source directory and its license remain alongside this adapter.
"""
from functools import partial
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor'))
from dinov2.models.vision_transformer import vit_base
from models.uad import INP_Former
from models.vision_transformer import Mlp, Aggregation_Block, Prototype_Block
from optimizers import StableAdamW


def build_model(backbone=None):
    encoder=vit_base(patch_size=14,img_size=518,block_chunks=0,init_values=1e-8,
                     num_register_tokens=4,interpolate_antialias=False,interpolate_offset=0.1)
    if backbone is not None:
        encoder.load_state_dict(torch.load(backbone,map_location='cpu'),strict=True)
    encoder.requires_grad_(False)
    dim=768
    bottleneck=nn.ModuleList([Mlp(dim,dim*4,dim,drop=0.)])
    prototype=nn.ParameterList([nn.Parameter(torch.randn(6,dim))])
    aggregation=nn.ModuleList([Aggregation_Block(dim=dim,num_heads=12,mlp_ratio=4.,qkv_bias=True,
                                                  norm_layer=partial(nn.LayerNorm,eps=1e-8))])
    decoder=nn.ModuleList([Prototype_Block(dim=dim,num_heads=12,mlp_ratio=4.,qkv_bias=True,
                                           norm_layer=partial(nn.LayerNorm,eps=1e-8)) for _ in range(8)])
    trainable=nn.ModuleList([bottleneck,aggregation,decoder,prototype])
    for module in trainable.modules():
        if isinstance(module,nn.Linear):
            nn.init.trunc_normal_(module.weight,std=0.01,a=-0.03,b=0.03)
            if module.bias is not None: nn.init.zeros_(module.bias)
        elif isinstance(module,nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)
    return INP_Former(encoder=encoder,bottleneck=bottleneck,aggregation=aggregation,decoder=decoder,
                      target_layers=[2,3,4,5,6,7,8,9],remove_class_token=True,
                      fuse_layer_encoder=[[0,1,2,3],[4,5,6,7]],fuse_layer_decoder=[[0,1,2,3],[4,5,6,7]],
                      prototype_token=prototype)


def reconstruction_loss(encoder_features,decoder_features,gather_loss):
    # Upstream global cosine reconstruction with adaptive hard-mining gradients.
    loss=0.
    for en,de in zip(encoder_features,decoder_features):
        a=en.detach().float()
        b=de.float()
        with torch.no_grad():
            point_dist=1-F.cosine_similarity(a,b,dim=1).unsqueeze(1)
            factor=(point_dist/point_dist.mean().clamp_min(1e-8)).pow(3)
        b.register_hook(lambda grad,factor=factor: grad*factor)
        loss=loss+(1-F.cosine_similarity(a.flatten(1),b.flatten(1),dim=1)).mean()
    return loss/len(encoder_features)+0.2*gather_loss.float()


def anomaly_maps(encoder_features,decoder_features,size=448):
    maps=[F.interpolate((1-F.cosine_similarity(en.float(),de.float(),dim=1)).unsqueeze(1),
                        size=(size,size),mode='bilinear',align_corners=False)
          for en,de in zip(encoder_features,decoder_features)]
    # Fixed scaling preserves comparisons across images; do not normalize each map independently.
    return (torch.stack(maps).mean(0).squeeze(1)/2).clamp(0,1)


def image_scores(maps):
    flat=maps.flatten(1)
    return flat.topk(max(1,int(flat.shape[1]*0.01)),dim=1).values.mean(1)
