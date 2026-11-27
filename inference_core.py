"""Inference operators extracted from the final deployed source.
INP-Former and DINOv2 license notices are preserved in vendor/.
"""
import sys, math, gc
from pathlib import Path
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent/'vendor'))
from dinov2.models.vision_transformer import vit_base
from models.uad import INP_Former
from models.vision_transformer import Mlp, Aggregation_Block, Prototype_Block
MEAN=torch.tensor([.485,.456,.406])[:,None,None]
STD=torch.tensor([.229,.224,.225])[:,None,None]
POOL=ThreadPoolExecutor(max_workers=8)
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

def anomaly_maps(encoder_features,decoder_features,size=448):
    maps=[F.interpolate((1-F.cosine_similarity(en.float(),de.float(),dim=1)).unsqueeze(1),
                        size=(size,size),mode='bilinear',align_corners=False)
          for en,de in zip(encoder_features,decoder_features)]
    # Fixed scaling preserves comparisons across images; do not normalize each map independently.
    return (torch.stack(maps).mean(0).squeeze(1)/2).clamp(0,1)

def image_scores(maps):
    flat=maps.flatten(1)
    return flat.topk(max(1,int(flat.shape[1]*0.01)),dim=1).values.mean(1)

def encode(model, images):
    x = model.encoder.prepare_tokens(images)
    features = []
    for i, block in enumerate(model.encoder.blocks):
        if i > model.target_layers[-1]: break
        x = block(x)
        if i in model.target_layers:
            features.append(x[:, 1+model.encoder.num_register_tokens:, :])
    return torch.stack([model.fuse_feature(features)] + [
        model.fuse_feature([features[i] for i in group])
        for group in model.fuse_layer_encoder], dim=1)

def head(model, cached):
    x = cached[:, 0]
    batch, tokens, _ = x.shape
    side = math.isqrt(tokens)
    assert side*side == tokens
    proto = model.prototype_token
    for block in model.aggregation:
        proto = block(proto.unsqueeze(0).repeat(batch, 1, 1), x)
    gather = model.gather_loss(x, proto)
    for block in model.bottleneck: x = block(x)
    decoded = []
    for block in model.decoder:
        x = block(x, proto)
        decoded.append(x)
    decoded = decoded[::-1]
    targets = [cached[:, i+1].permute(0, 2, 1).reshape(batch, -1, side, side).contiguous()
               for i in range(len(model.fuse_layer_encoder))]
    outputs = [model.fuse_feature([decoded[i] for i in group]).permute(0, 2, 1)
               .reshape(batch, -1, side, side).contiguous() for group in model.fuse_layer_decoder]
    return targets, outputs, gather

@torch.no_grad()
def encoder_features(model, images):
    x = model.encoder.prepare_tokens(images)
    features = []
    for i, block in enumerate(model.encoder.blocks):
        if i > model.target_layers[-1]: break
        x = block(x)
        if i in model.target_layers:
            features.append(x[:, 1+model.encoder.num_register_tokens:, :])
    return torch.stack([model.fuse_feature([features[i] for i in group])
                        for group in model.fuse_layer_encoder], dim=1)

def normalize(features):
    assert features.dtype == torch.float32 and torch.isfinite(features).all()
    assert features.norm(dim=-1).min() > 1e-8
    return F.normalize(features, dim=-1)

def make_bank(features):
    # Input [normal groups, five cameras, two layer groups, patches, channels].
    assert features.ndim == 5 and features.shape[1:3] == (5, 2)
    groups, cameras, layers, patches, channels = features.shape
    return normalize(features).permute(1, 2, 0, 3, 4).reshape(cameras, layers, groups*patches, channels).contiguous()

def nearest_distance(query, bank, chunk=512):
    assert query.ndim == bank.ndim == 2 and query.shape[-1] == bank.shape[-1]
    assert query.dtype == bank.dtype == torch.float32
    out = []
    for part in query.split(chunk):
        best = (part @ bank.T).max(dim=1).values
        out.append(((1-best)/2).clamp(0, 1))
    return torch.cat(out)

def transform(im,size,box=None):
    if box is not None:im=im.crop(box)
    a=np.asarray(im.resize((size,size),Image.Resampling.BICUBIC),dtype=np.float32)/255
    return (torch.from_numpy(a).permute(2,0,1)-MEAN)/STD

def predict_cached(model,features,batch=24):
    result={'reconstruction':[],'prototype':[]}
    with torch.inference_mode():
        for begin in range(0,len(features),batch):
            x=features[begin:begin+batch].cuda()
            en,de,_=head(model,x)
            rec=torch.stack([(1-F.cosine_similarity(u,v,dim=1))/2 for u,v in zip(en,de)]).mean(0)
            side=math.isqrt(x.shape[2]);pro=(model.distance/2).reshape(-1,side,side)
            assert torch.isfinite(rec).all() and torch.isfinite(pro).all()
            result['reconstruction'].append(rec.cpu().numpy());result['prototype'].append(pro.cpu().numpy())
    return {k:np.concatenate(v) for k,v in result.items()}

def load_model_weights(model,path):
    ck=torch.load(path,map_location='cpu');model.load_state_dict(ck['model']);del ck;gc.collect();model.eval()

def per_image_distances(z,qi,chunk=256):
    # z: group x patch x dimension for ONE camera and ONE feature layer.
    others=torch.cat([z[:qi],z[qi+1:]],0);n,p,d=others.shape;ref=others.reshape(n*p,d).T
    values=[]
    for start in range(0,p,chunk):
        sim=z[qi,start:start+chunk]@ref
        values.append(((1-sim.reshape(-1,n,p).amax(-1))/2).clamp(0,1))
    return torch.cat(values,0)

def upper_mutual(features):
    ng,nv,nl,p,dim=features.shape;side=math.isqrt(p);out={};lows=[]
    for radius in [1,3]:
        cameras=[];lowcam=[]
        for v in range(5):
            layers=[];lowlay=[]
            for l in range(nl):
                z=features[:,v,l].cuda().float()
                if radius>1:z=F.avg_pool2d(z.permute(0,2,1).reshape(ng,dim,side,side),radius,1,radius//2,count_include_pad=False).flatten(2).transpose(1,2)
                z=F.normalize(z,dim=-1);vals=[];low=[]
                for q in range(ng):
                    d=per_image_distances(z,q).sort(-1).values
                    lo=int(.6*(ng-1));hi=max(lo+1,math.ceil(.9*(ng-1)))
                    vals.append(d[:,lo:hi].mean(-1).reshape(side,side).cpu().numpy())
                    low.append(d[:,:max(1,math.ceil(.3*(ng-1)))].mean(-1).reshape(side,side).cpu().numpy())
                layers.append(np.stack(vals));lowlay.append(np.stack(low))
            cameras.append(np.mean(layers,0));lowcam.append(np.mean(lowlay,0))
        high=np.stack(cameras,1).reshape(ng*5,side,side);lows.append(np.stack(lowcam,1).reshape(ng*5,side,side))
        if radius==1:out['upper']=high;out['local_upper']=high*.5
        else:out['local_upper']+=high*.5
    out['hybrid']=.5*out['local_upper']+.25*lows[0]+.25*lows[1]
    return out

@torch.inference_mode()
def reference_maps(features,radii=(1,3,5)):
    ng,nv,nl,patches,dim=features.shape;side=math.isqrt(patches);out={}
    for radius in radii:
        camera_maps={k:[] for k in ['low','u6090']}
        for v in range(nv):
            layer_maps={k:[] for k in camera_maps}
            for l in range(nl):
                z=features[:,v,l].cuda().float()
                if radius>1:z=F.avg_pool2d(z.permute(0,2,1).reshape(ng,dim,side,side),radius,1,radius//2,count_include_pad=False).flatten(2).transpose(1,2)
                z=F.normalize(z,dim=-1);qs={k:[] for k in camera_maps}
                for q in range(ng):
                    d=per_image_distances(z,q,chunk=256).sort(-1).values
                    qs['low'].append(d[:,:max(1,math.ceil(.3*(ng-1)))].mean(-1).reshape(side,side).cpu().numpy())
                    for name,lo,hi in [('u6090',.6,.9)]:
                        a=int(lo*(ng-1));b=max(a+1,math.ceil(hi*(ng-1)))
                        qs[name].append(d[:,a:b].mean(-1).reshape(side,side).cpu().numpy())
                for k in camera_maps:layer_maps[k].append(np.stack(qs[k]))
            for k in camera_maps:camera_maps[k].append(np.mean(layer_maps[k],0))
        for k in camera_maps:out[f'r{radius}_{k}']=np.stack(camera_maps[k],1).reshape(ng*nv,side,side)
    return out

def coarse(raw,size,option):
    return sum(w*((1-option['upper'])*raw[f's{size}_r{r}_low']+option['upper']*raw[f's{size}_r{r}_{option["interval"]}']) for r,w in option['radii'])

def dense(x):return F.interpolate(torch.from_numpy(x)[:,None],(448,448),mode='bilinear',align_corners=False)[:,0].numpy()

def ranks(x):
    _,inv,count=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(count)-count/2)[inv]/len(x)

