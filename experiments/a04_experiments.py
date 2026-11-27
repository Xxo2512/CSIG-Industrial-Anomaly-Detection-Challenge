"""Train-only synthetic selection for A04. Test predictions are a separate frozen phase."""
import argparse,collections,csv,gc,hashlib,io,json,math,shutil,sys,time,zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageDraw,ImageFilter,ImageChops
import torch
from torch.nn import functional as F
ROOT=Path('/root/autodl-tmp/tianchi-532482')
BASE=Path('/root/tianchi-submissions/a03_reference_fusion')
RUN=Path('/root/tianchi-submissions/a04_experiments')
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'team/leader/v2'))
sys.path.insert(0,str(ROOT/'team/member_a'))
from competition_model import build_model
from normal_reference import encoder_features,make_bank,nearest_distance
from prediction_cache import atomic_json,sha256
from a03_proxy_selection import metrics,comparison,seed_for
from role_a.reference_bank import ReferenceBank

CK=ROOT/'runs/a02_full_200ep/model_epoch_200.pt'
CKHASH='46e185a68214d85d10d2709be41c8c85c40cc8e8fac030c15bfa45a2b633d717'
FAMILIES=['scratch','stain','displacement','tiny_spot']
BRANCHES=['r448','r672','r896','tiles','knn3','spatial02','spatial05','member_random','member_coverage']
OPTIONS=[{'id':'A03R','parts':{'r448':1.}}]+[
    {'id':b,'parts':{b:1.}} for b in BRANCHES if b!='r448']+[
    {'id':'global_'+b,'parts':{'r448':.5,b:.5}} for b in ['r672','r896','tiles','member_random','member_coverage']]
CAL=json.loads((BASE/'calibration.json').read_text())
MEAN=torch.tensor([.485,.456,.406])[:,None,None]
STD=torch.tensor([.229,.224,.225])[:,None,None]
POOL=ThreadPoolExecutor(max_workers=8)

def load_image(path):
    p=Path(path);p=p if p.is_absolute() else ROOT/p
    with Image.open(p) as im:return im.convert('RGB')

def transform(im,size,box=None):
    if box is not None:im=im.crop(box)
    a=np.asarray(im.resize((size,size),Image.Resampling.BICUBIC),dtype=np.float32)/255
    return (torch.from_numpy(a).permute(2,0,1)-MEAN)/STD

def cropboxes(w,h):
    cw=round(w*2/3);ch=round(h*2/3)
    return [(x,y,x+cw,y+ch) for y in [0,h-ch] for x in [0,w-cw]]

def extract(model,images,size,batch=8,last=False,tile=None):
    arrays=list(POOL.map(lambda im:transform(im,size,None if tile is None else cropboxes(*im.size)[tile]),images))
    features=[];lasts=[]
    for start in range(0,len(arrays),batch):
        x=torch.stack(arrays[start:start+batch]).cuda()
        if last:
            t=model.encoder.prepare_tokens(x);fs=[]
            for j,block in enumerate(model.encoder.blocks):
                if j>model.target_layers[-1]:break
                t=block(t)
                if j in model.target_layers:fs.append(t[:,1+model.encoder.num_register_tokens:])
            feat=torch.stack([model.fuse_feature([fs[i] for i in group]) for group in model.fuse_layer_encoder],1)
            lasts.append(fs[-1].cpu())
        else:feat=encoder_features(model,x)
        features.append(feat.cpu())
    out=torch.cat(features)
    return (out,torch.cat(lasts)) if last else out

def matched(q,bank,grid,extras=False):
    # q=[query,2,patches,channels], bank=[5,2,normal patches,channels].
    result={k:[] for k in (['main','knn3','spatial02','spatial05'] if extras else ['main'])}
    for i,(query,camera) in enumerate(q):
        layer_results={k:[] for k in result}
        query=F.normalize(query.cuda(),dim=-1)
        for layer in range(2):
            if not extras:
                layer_results['main'].append(nearest_distance(query[layer],bank[camera,layer],256))
                continue
            yy,xx=torch.meshgrid(torch.arange(grid,device='cuda'),torch.arange(grid,device='cuda'),indexing='ij')
            coords=torch.stack([yy.flatten(),xx.flatten()],1).float()/grid
            bc=coords.repeat(bank.shape[2]//(grid*grid),1)
            chunks={k:[] for k in result}
            for start in range(0,grid*grid,256):
                d=((1-query[layer,start:start+256]@bank[camera,layer].T)/2).clamp(0,1)
                near=d.topk(3,largest=False,dim=1).values
                chunks['main'].append(near[:,0]);chunks['knn3'].append(near.mean(1))
                qc=coords[start:start+256]
                pd=((qc[:,None,:]-bc[None,:,:])**2).sum(-1)
                for key,weight in [('spatial02',.02),('spatial05',.05)]:
                    chunks[key].append((d+weight*pd).min(1).values)
            for key in result:layer_results[key].append(torch.cat(chunks[key]))
        for key in result:result[key].append(torch.stack(layer_results[key]).mean(0).reshape(grid,grid).cpu().numpy())
    return {k:np.stack(v) for k,v in result.items()}

def dense(raw,key):
    if key!='tiles':
        return F.interpolate(torch.from_numpy(raw)[:,None],size=(448,448),mode='bilinear',align_corners=False)[:,0].numpy()
    acc=np.zeros((len(raw),448,448),np.float32);weights=np.zeros((448,448),np.float32)
    for tile,(x0,y0,x1,y1) in enumerate(cropboxes(448,448)):
        h=y1-y0;w=x1-x0
        wy=np.maximum(.05,np.sin(np.pi*(np.arange(h)+.5)/h)).astype(np.float32)
        wx=np.maximum(.05,np.sin(np.pi*(np.arange(w)+.5)/w)).astype(np.float32)
        weight=wy[:,None]*wx[None,:]
        a=F.interpolate(torch.from_numpy(raw[:,tile])[:,None],size=(h,w),mode='bilinear',align_corners=False)[:,0].numpy()
        acc[:,y0:y1,x0:x1]+=a*weight;weights[y0:y1,x0:x1]+=weight
    assert weights.min()>0
    return acc/weights

def compute(model,train_images,queries,cameras,cat,branches):
    out={};timing={}
    for size in [448,672,896]:
        key=f'r{size}';need=(key in branches or (size==448 and any(b in branches for b in ['knn3','spatial02','spatial05','member_random','member_coverage'])))
        if not need:continue
        start=time.time();last=size==448 and any(b.startswith('member_') for b in branches)
        tf=extract(model,train_images,size,batch=8 if size<896 else 4)
        bank=make_bank(tf.reshape(18,5,2,(size//14)**2,768).cuda());del tf
        qf=extract(model,queries,size,batch=8 if size<896 else 4,last=last)
        if last:qf,lastfeat=qf
        extra=size==448 and any(b in branches for b in ['knn3','spatial02','spatial05'])
        maps=matched(list(zip(qf,cameras)),bank,size//14,extra)
        out[key]=maps.pop('main');out.update(maps);del bank,qf
        if last:
            for method in ['random','coverage']:
                bkey='member_'+method
                if bkey not in branches:continue
                with ReferenceBank(ROOT/f'team/member_a/reference_v1/{method}') as rb:
                    assert rb.config['source_checkpoint_id']=='sha256:'+CKHASH
                    idx=rb.candidate_indices(cat,0,'category')
                    mb=F.normalize(torch.from_numpy(np.array(rb.features[idx],dtype=np.float32)).cuda(),dim=-1)
                    pred=[]
                    for query in lastfeat:
                        d=nearest_distance(F.normalize(query.cuda(),dim=-1),mb,256)
                        pred.append(d.reshape(32,32).cpu().numpy())
                    out[bkey]=np.stack(pred);del mb
            del lastfeat
        timing[key]=time.time()-start
    if 'tiles' in branches:
        start=time.time();tiles=[]
        for t in range(4):
            tf=extract(model,train_images,448,tile=t)
            bank=make_bank(tf.reshape(18,5,2,1024,768).cuda());del tf
            qf=extract(model,queries,448,tile=t)
            tiles.append(matched(list(zip(qf,cameras)),bank,32)['main']);del bank,qf
        out['tiles']=np.stack(tiles,axis=1);timing['tiles']=time.time()-start
    return out,timing

def synthetic(im,family,seed):
    # Paint in native image coordinates, then derive a common 448-pixel ground truth.
    rng=np.random.default_rng(seed);rgb=np.asarray(im.resize((448,448),Image.Resampling.BICUBIC),dtype=np.float32)/255
    border=np.concatenate([rgb[:8].reshape(-1,3),rgb[-8:].reshape(-1,3),rgb[:,:8].reshape(-1,3),rgb[:,-8:].reshape(-1,3)])
    fg=np.linalg.norm(rgb-np.median(border,axis=0),axis=2)>.1
    fg[:25]=False;fg[-25:]=False;fg[:,:25]=False;fg[:,-25:]=False
    inner=F.avg_pool2d(torch.from_numpy(fg.astype(np.float32))[None,None],15,1,7)[0,0].numpy()>.95
    eligible=np.argwhere(inner if inner.sum()>25 else fg);assert len(eligible)>0
    cy,cx=eligible[rng.integers(len(eligible))]
    small=Image.new('L',(448,448));d=ImageDraw.Draw(small)
    if family=='scratch':
        length=int(rng.integers(20,65));ang=rng.uniform(0,np.pi);dx=np.cos(ang)*length/2;dy=np.sin(ang)*length/2
        d.line((cx-dx,cy-dy,cx+dx,cy+dy),fill=180,width=int(rng.integers(1,4)))
    elif family=='stain':
        rx=int(rng.integers(5,14));ry=int(rng.integers(4,12));d.ellipse((cx-rx,cy-ry,cx+rx,cy+ry),fill=170)
        small=small.filter(ImageFilter.GaussianBlur(.8))
    elif family=='displacement':
        rx=int(rng.integers(7,15));ry=int(rng.integers(7,15));d.rectangle((cx-rx,cy-ry,cx+rx,cy+ry),fill=230)
    else:
        radius=int(rng.integers(2,5));d.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=210)
    a=np.asarray(small).copy();a[~fg]=0;small=Image.fromarray(a)
    mask=small.resize(im.size,Image.Resampling.BILINEAR)
    if family=='displacement':target=ImageChops.offset(im,round(im.width*.083),-round(im.height*.097))
    else:
        color=(40,20,10) if family=='stain' else ((235,235,235) if rng.random()<.5 else (20,20,20))
        target=Image.new('RGB',im.size,color)
    changed=Image.composite(target,im,mask)
    diff=np.max(np.abs(np.asarray(changed.resize((448,448),Image.Resampling.BICUBIC),dtype=np.float32)/255-rgb),axis=2)
    gt=(a>12)&(diff>1/255)
    assert 5<=gt.sum()<448*448*.05
    return changed,gt.astype(np.uint8),{'family':family,'seed':seed,'center_xy':[int(cx),int(cy)],'mask_pixels':int(gt.sum())}

def evaluate(cat,raw,masks,desc):
    arrays={k:dense(v,k) for k,v in raw.items()}
    target=CAL[cat]['normal_A02_q995'];scales={}
    for key,a in arrays.items():
        scales[key]=CAL[cat]['scale'] if key=='r448' else float(np.clip(target/np.quantile(a[:10],.995),.1,10))
        arrays[key]=np.clip(a*scales[key],0,1)
    res={}
    for option in OPTIONS:
        maps=sum(arrays[k]*weight for k,weight in option['parts'].items())
        encoded=np.rint(np.sqrt(np.clip(maps,0,1))*255).astype(np.uint8)
        nh=np.stack([np.bincount(x.ravel(),minlength=256) for x in encoded[:10]])
        families={f:[np.zeros(256,np.int64),nh.sum(0).copy()] for f in ['all']+FAMILIES}
        for j,di in enumerate(desc):
            a=encoded[10+j];m=masks[j].astype(bool);g=di['source_group_index'];v=di['camera']
            pos=np.bincount(a[m],minlength=256)
            neg=np.bincount(a[~m],minlength=256)+nh[g*5:g*5+5].sum(0)-nh[g*5+v]
            for f in ['all',di['family']]:families[f][0]+=pos;families[f][1]+=neg
        res[option['id']]={f:metrics(*h) for f,h in families.items()}
    return res,scales

def summarize(per,cats):
    return {o['id']:{f:{m:float(np.mean([per[c][o['id']][f][m] for c in cats])) for m in ['P-AUROC','P-AP','P-F1max','S_seg_proxy']} for f in ['all']+FAMILIES} for o in OPTIONS}

def initialize():
    torch.set_num_threads(2);torch.manual_seed(532482)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert sha256(CK)==CKHASH
    model=build_model().cuda();saved=torch.load(CK,map_location='cpu');model.load_state_dict(saved['model']);del saved
    model.eval().requires_grad_(False)
    return model

def read_data():
    data={k:json.loads((ROOT/f'data/manifests/{k}.json').read_text()) for k in ['train_normal','val_normal']}
    assert len(data['train_normal'])==900 and len(data['val_normal'])==100
    assert not {r['group_folder'] for r in data['train_normal']}&{r['group_folder'] for r in data['val_normal']}
    result={}
    for name,rows in data.items():
        d=collections.defaultdict(list)
        for r in rows:
            assert r['label']==0
            assert all((ROOT/p).resolve().is_relative_to(ROOT/'data/train_raw') for p in r['views'])
            d[r['category']].append(r)
        result[name]={cat:sorted(rr,key=lambda r:r['group_folder']) for cat,rr in d.items()}
    return result

def pilot_checks(model,train_images):
    checks={}
    for size in [448,672,896]:
        start=time.time();f=extract(model,train_images[:2],size,batch=2)
        assert f.shape==(2,2,(size//14)**2,768) and torch.isfinite(f).all()
        q=F.normalize(f[0,0].cuda(),dim=-1);err=nearest_distance(q[:23],q,23).max().item();assert err<1e-6
        checks[str(size)]={'shape':list(f.shape),'seconds':time.time()-start,'self_retrieval_max':err}
    const=dense(np.ones((2,4,32,32),np.float32)*.17,'tiles')
    assert np.allclose(const,.17,atol=1e-6)
    # Position-aware matching and k3 have exactly known outcomes on identical features.
    q=torch.ones((2,4,3));bank=F.normalize(torch.ones((5,2,12,3),device='cuda'),dim=-1)
    got=matched([(q,0)],bank,2,True)
    assert all(np.max(a)<1e-6 for a in got.values())
    checks['tile_stitch_constant_preserved']=True;checks['matching_synthetic_identity']=True
    return checks

def run_diagnostic(pilot=False):
    target=Path(str(RUN)+'_pilot') if pilot else RUN
    target.mkdir(exist_ok=False);(target/'coarse').mkdir()
    began=time.time();data=read_data();cats=sorted(data['train_normal'])
    oldconfig=json.loads(Path('/root/tianchi-submissions/a03_proxy_selection/config.json').read_text())
    dev=oldconfig['development_categories'];confirm=oldconfig['confirmation_categories']
    if pilot:cats=[cats[0]]
    cfg={'options':OPTIONS,'branches':BRANCHES,'development_categories':dev,'confirmation_categories':confirm,
         'families':FAMILIES,'seed_version':'native_defects_20260910_v1',
         'classification':'A02 CSV unchanged','normal_reference_groups':900,'normal_holdout_groups':100,
         'test_images_used':False,'real_anomaly_validation':False,
         'selection_rule':'highest development macro mean(P-AUROC,P-AP,P-F1max); confirmation paired category bootstrap lower CI > 0 against A03R and at least 3/4 family improvements; otherwise retain A03R',
         'limitation':'same normal holdout/categories used in earlier synthetic experiments, new native-resolution defect realizations; not a fresh independent real-anomaly validation set',
         'checkpoint_sha256':CKHASH,'source_sha256':sha256(Path(__file__))}
    atomic_json(target/'config.json',cfg);shutil.copy2(__file__,target/'source.py')
    model=initialize();per={};scales={};traces={};timings={}
    with torch.inference_mode():
        for ci,cat in enumerate(cats):
            atomic_json(target/'status.json',{'state':'running','category':cat,'completed_categories':ci,'total':len(cats),'elapsed_seconds':time.time()-began})
            train_rows=data['train_normal'][cat];val_rows=data['val_normal'][cat]
            train_images=list(POOL.map(load_image,[v for r in train_rows for v in r['views']]))
            normal=list(POOL.map(load_image,[v for r in val_rows for v in r['views']]))
            if ci==0:atomic_json(target/'mechanism_checks.json',pilot_checks(model,train_images))
            modified=[];masks=[];desc=[]
            for g in range(2):
                for fi,family in enumerate(FAMILIES):
                    camera=(sorted(data['train_normal']).index(cat)+g*3+fi)%5
                    seed=seed_for('20260910_native_'+cat+val_rows[g]['group_folder']+family)
                    for attempt in range(20):
                        try:im,mask,di=synthetic(normal[g*5+camera],family,seed+attempt);break
                        except AssertionError:
                            if attempt==19:raise
                    di.update(camera=camera,source_group_index=g,source_group=val_rows[g]['group_folder'])
                    modified.append(im);masks.append(mask);desc.append(di)
            queries=normal+modified;cameras=list(range(5))*2+[d['camera'] for d in desc]
            raw,timing=compute(model,train_images,queries,cameras,cat,BRANCHES)
            masks=np.stack(masks);per[cat],scales[cat]=evaluate(cat,raw,masks,desc)
            dest=target/'coarse'/f'{ci:02d}.npz';np.savez_compressed(dest,**raw,masks=masks)
            traces[cat]={'file':str(dest.relative_to(target)),'sha256':sha256(dest),'defects':desc,
                         'normal_groups':[r['group_folder'] for r in val_rows]}
            timings[cat]=timing
            if ci in [0,25]:
                canvas=Image.new('RGB',(448*3,448*4))
                for j in range(4):
                    source=normal[desc[j]['camera']]
                    for col,im in enumerate([source,modified[j],Image.fromarray(masks[j]*255).convert('RGB')]):
                        canvas.paste(im.resize((448,448)),(col*448,j*448))
                canvas.resize((756,1008)).save(target/f'preview_{ci}.png')
            atomic_json(target/'per_category_metrics.json',per);atomic_json(target/'scales.json',scales)
            atomic_json(target/'trace.json',traces);atomic_json(target/'timings.json',timings)
            print(json.dumps({'category':cat,'done':ci+1,'total':len(cats),'seconds':time.time()-began,'branch_times':timing}),flush=True)
            del raw,train_images,queries,normal,modified;gc.collect()
    if pilot:
        atomic_json(target/'report.json',{'state':'complete','pilot_only':True,'seconds':time.time()-began,'timings':timings})
        return
    development=summarize(per,dev);confirmation=summarize(per,confirm)
    chosen=max(OPTIONS,key=lambda o:development[o['id']]['all']['S_seg_proxy'])
    comp=comparison(per,confirm,chosen['id'],'A03R')
    family_wins=sum(confirmation[chosen['id']][f]['S_seg_proxy']>confirmation['A03R'][f]['S_seg_proxy'] for f in FAMILIES)
    gate=comp['paired_category_bootstrap_95CI'][0]>0 and family_wins>=3
    selected=chosen if gate else OPTIONS[0]
    result={'state':'complete','development_best':chosen,'selected':selected,'confirmation_gate_passed':gate,
            'comparison_vs_A03R':comp,'family_wins':family_wins,'development':development,'confirmation':confirmation,
            'seconds':time.time()-began,'real_anomaly_validation':False,'official_score_prediction':None}
    atomic_json(target/'report.json',result);atomic_json(target/'status.json',{'state':'complete','selected':selected,'gate':gate})
    print(json.dumps({k:v for k,v in result.items() if k not in ['development','confirmation']},indent=2),flush=True)

def export():
    report=json.loads((RUN/'report.json').read_text());selected=report['selected']
    assert report['confirmation_gate_passed'] and selected['id']!='A03R','No supported change; do not consume submission'
    out=Path('/root/tianchi-submissions/a04_selected');out.mkdir(exist_ok=False)
    (out/'submission').mkdir();(out/'raw').mkdir()
    scales=json.loads((RUN/'scales.json').read_text());data=read_data()
    test=json.loads((ROOT/'data/manifests/test_a_unlabeled.json').read_text());bycat=collections.defaultdict(list)
    for r in test:assert r['label'] is None;bycat[r['category']].append(r)
    assert len(test)==750 and len(bycat)==50
    csvbytes=Path('/root/tianchi-submissions/a02_full_200ep_20260909_fp32/submission/submission.csv').read_bytes()
    rows=list(csv.DictReader(io.StringIO(csvbytes.decode('utf-8'))));assert {r['group_folder'] for r in rows}=={r['group_folder'] for r in test}
    (out/'submission/submission.csv').write_bytes(csvbytes)
    config={'selected':selected,'source_sha256':sha256(Path(__file__)),'selection_report_sha256':sha256(RUN/'report.json'),
            'scales_sha256':sha256(RUN/'scales.json'),'checkpoint_sha256':CKHASH,'classification':'A02 CSV byte-identical',
            'csv_sha256':sha256(out/'submission/submission.csv'),'test_manifest_sha256':sha256(ROOT/'data/manifests/test_a_unlabeled.json')}
    atomic_json(out/'config.json',config);model=initialize();metadata={};began=time.time()
    with torch.inference_mode():
        for ci,cat in enumerate(sorted(bycat)):
            rr=sorted(bycat[cat],key=lambda r:r['group_folder'])
            ti=list(POOL.map(load_image,[v for r in data['train_normal'][cat] for v in r['views']]))
            queries=list(POOL.map(load_image,[v for r in rr for v in r['views']]))
            raw,times=compute(model,ti,queries,list(range(5))*len(rr),cat,list(selected['parts']))
            maps=sum(np.clip(dense(raw[k],k)*scales[cat][k],0,1)*w for k,w in selected['parts'].items())
            encoded=np.rint(np.sqrt(np.clip(maps,0,1))*255).astype(np.uint8)
            rawfile=out/'raw'/f'{ci:02d}.npz';np.savez_compressed(rawfile,**{k:raw[k] for k in selected['parts']})
            for i,r in enumerate(rr):
                p=out/'submission/predicted_masks'/r['group_folder'];p.mkdir(parents=True)
                for v in range(5):Image.fromarray(encoded[i*5+v],mode='L').save(p/f'{v}_mask.png')
            metadata[cat]={'groups':[r['group_folder'] for r in rr],'raw_file':str(rawfile.relative_to(out)),'sha256':sha256(rawfile),'branch_times':times}
            atomic_json(out/'status.json',{'state':'exporting','done':ci+1,'total':50,'elapsed_seconds':time.time()-began})
            print(json.dumps({'export_category':cat,'done':ci+1,'seconds':time.time()-began}),flush=True)
            del ti,queries,raw,maps,encoded;gc.collect()
    atomic_json(out/'raw_metadata.json',metadata)
    archive=out/'A04_Selected_TestA.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(out/'submission/submission.csv','submission.csv')
        for p in sorted((out/'submission/predicted_masks').rglob('*.png')):z.write(p,p.relative_to(out/'submission').as_posix())
    expected={'submission.csv'}|{f'predicted_masks/{r["group_folder"]}/{v}_mask.png' for r in test for v in range(5)}
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==3751 and set(z.namelist())==expected and z.testzip() is None
        assert z.read('submission.csv')==csvbytes
        for cat,entry in metadata.items():
            p=out/entry['raw_file'];assert sha256(p)==entry['sha256']
            with np.load(p) as raw:maps=sum(np.clip(dense(raw[k],k)*scales[cat][k],0,1)*w for k,w in selected['parts'].items())
            encoded=np.rint(np.sqrt(np.clip(maps,0,1))*255).astype(np.uint8)
            for i,g in enumerate(entry['groups']):
                for v in range(5):
                    with Image.open(io.BytesIO(z.read(f'predicted_masks/{g}/{v}_mask.png'))) as im:
                        assert im.mode=='L' and im.size==(448,448) and np.array_equal(np.asarray(im),encoded[i*5+v])
    audit={'passed':True,'groups':750,'masks':3750,'csv_identical_A02':True,'all_masks_exact_replay':True,
           'zip_sha256':sha256(archive),'zip_bytes':archive.stat().st_size,'seconds':time.time()-began,'selected':selected,'official_submission_performed':False}
    atomic_json(out/'audit.json',audit);atomic_json(out/'status.json',{'state':'complete'})
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['pilot','diagnostic','export']);args=p.parse_args()
    if args.mode=='export':export()
    else:run_diagnostic(args.mode=='pilot')
