"""Generate predictions from competition images and the selected model weights."""
import argparse, csv, gc, io, json, time, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import inference_core as c

HERE=Path(__file__).resolve().parent
OPTION={'scales':[[448,.5],[672,.5]],'radii':[[1,.5],[3,.5]],'upper':.5,'interval':'u6090','weight':.8,'gamma':1.}

def write_json(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)

def load_images(root,rows):
    def load(p):
        with Image.open(root/p) as im:return im.convert('RGB')
    return list(c.POOL.map(load,[p for r in rows for p in r['views']]))

def extract_reference(model,images,size):
    arrays=list(c.POOL.map(lambda im:c.transform(im,size),images));parts=[]
    batch=8 if size<896 else 4
    for start in range(0,len(arrays),batch):
        parts.append(c.encoder_features(model,torch.stack(arrays[start:start+batch]).cuda()).cpu())
    return torch.cat(parts)

def seen_prediction(model,train_images,images,scales):
    raw={}
    for size in [448,896]:
        tf=extract_reference(model,train_images,size)
        bank=c.make_bank(tf.reshape(18,5,2,(size//14)**2,768).cuda());del tf
        qf=extract_reference(model,images,size);maps=[]
        for i,query in enumerate(qf):
            query=c.F.normalize(query.cuda(),dim=-1)
            layers=[c.nearest_distance(query[l],bank[i%5,l],256) for l in range(2)]
            maps.append(torch.stack(layers).mean(0).reshape(size//14,size//14).cpu().numpy())
        raw[f'r{size}']=np.stack(maps);del bank,qf
    maps=sum(np.clip(c.dense(raw[k])*scales[k],0,1)*w for k,w in [('r448',.5),('r896',.5)])
    png=np.rint(np.sqrt(np.clip(maps,0,1))*255).astype(np.uint8)
    tensors=list(c.POOL.map(lambda im:c.transform(im,448),images));vs=[]
    for start in range(0,len(tensors),20):
        en,de,_=model(torch.stack(tensors[start:start+20]).cuda())
        vs.extend(c.image_scores(c.anomaly_maps(en,de)).cpu().tolist())
    scores=[str(float(v)) for v in np.array(vs).reshape(-1,5).max(1)]
    return png,scores,raw

def unseen_prediction(model,images):
    raw={}
    for size,batch in [(448,16),(672,8)]:
        rec=[];pro=[]
        for start in range(0,len(images),batch):
            x=torch.stack(list(c.POOL.map(lambda im:c.transform(im,size),images[start:start+batch]))).cuda()
            f=c.encode(model,x);pred=c.predict_cached(model,f,batch=batch)
            rec.append(pred['reconstruction'])
            if size==448:pro.append(pred['prototype'])
        raw[f'reconstruction{size}']=np.concatenate(rec)
        if size==448:raw['prototype448']=np.concatenate(pro)
        del x,f,pred,rec,pro
    base=.375*c.dense(raw['reconstruction448'])+.375*c.dense(raw['reconstruction672'])+.25*c.dense(raw['prototype448'])
    mixed=np.zeros_like(base);anchor=float(np.quantile(base,.995));ratios={}
    for size,batch in [(448,24),(672,12)]:
        parts=[]
        for start in range(0,len(images),batch):
            x=torch.stack(list(c.POOL.map(lambda im:c.transform(im,size),images[start:start+batch]))).cuda()
            parts.append(c.encode(model,x)[:,1:].cpu())
        features=torch.cat(parts).reshape(len(images)//5,5,2,(size//14)**2,768)
        if size==448:
            # The deployed 448 branch retains its original arithmetic order.
            mutual=c.upper_mutual(features)['hybrid']
        else:
            part=c.reference_maps(features,radii=(1,3))
            mutual=c.coarse({f's{size}_{k}':v for k,v in part.items()},size,OPTION)
            del part
        raw[f'mutual{size}']=mutual
        mm=c.dense(mutual)
        ratio=float(np.clip(anchor/max(float(np.quantile(mm,.995)),1e-8),.25,4))
        ratios[str(size)]=ratio;mixed+=.5*np.clip(mm*ratio,0,1)
        del parts,features,x,mm,mutual
    # Preserve the deployed arithmetic expressions for segmentation and scores.
    maps=np.clip((1-OPTION['weight'])*base+OPTION['weight']*mixed,0,1)
    png=np.rint(maps*255).astype(np.uint8)
    maps=np.clip(.2*base+.8*mixed,0,1);flat=maps.reshape(len(maps),-1)
    k=max(1,int(flat.shape[1]*.001))
    top=np.partition(flat,-k,axis=1)[:,-k:].mean(1).reshape(-1,5).max(1)
    scores=[format(float(v),'.12g') for v in c.ranks(top)]
    return png,scores,raw

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True,help='Root containing the data/ paths in config manifests')
    p.add_argument('--checkpoint',type=Path,default=HERE/'weights/model_epoch_200.pt')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path,help='Original submission ZIP for optional result comparison')
    p.add_argument('--categories',nargs='+',help='Optional category subset for a smoke run')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--save-coarse',action='store_true',help='Save intermediate predictions for diagnosing numerical differences')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    started=time.time();assert torch.cuda.is_available(),'An NVIDIA CUDA GPU is required'
    torch.manual_seed(532482);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    rows=json.loads((HERE/'config/test_b_unlabeled.json').read_text())
    train=json.loads((HERE/'config/train_normal.json').read_text());scales=json.loads((HERE/'config/seen_scales.json').read_text())
    tr=defaultdict(list);bycat=defaultdict(list)
    for r in train:tr[r['category']].append(r)
    for r in rows:bycat[r['category']].append(r)
    categories=sorted(set(bycat)&set(tr))+sorted(set(bycat)-set(tr))
    if a.categories:
        assert set(a.categories)<=set(categories)
        categories=[x for x in categories if x in a.categories]
    contract={'checkpoint':str(a.checkpoint.resolve()),'data_root':str(a.data_root.resolve()),'torch':torch.__version__,'numpy':np.__version__,'gpu':torch.cuda.get_device_name(),'tf32':False}
    write_json(a.output/'environment.json',contract)
    model=c.build_model().cuda();c.load_model_weights(model,a.checkpoint)
    original_trainability={name:p.requires_grad for name,p in model.named_parameters()}
    ref=zipfile.ZipFile(a.reference) if a.reference else None
    expected={r['group_folder']:r['anomaly_score'] for r in csv.DictReader(io.StringIO(ref.read('submission.csv').decode()))} if ref else {}
    results={};scores={}
    with torch.inference_mode():
        for ci,cat in enumerate(categories):
            catfile=a.output/(cat+'.json')
            if a.resume and catfile.exists():
                old=json.loads(catfile.read_text());results[cat]=old;scores.update(old['scores']);continue
            assert not catfile.exists(),'Output already exists; use a fresh directory or --resume'
            write_json(a.output/'status.json',{'state':'running','category':cat,'done':ci,'total':len(categories),'seconds':time.time()-started})
            t=time.time();rr=sorted(bycat[cat],key=lambda r:r['group_folder']);images=load_images(a.data_root,rr)
            if cat in tr:
                model.requires_grad_(False)
                torch.set_num_threads(2);training=sorted(tr[cat],key=lambda r:r['group_folder'])
                assert len(training)==18
                normal=load_images(a.data_root,training)
                png,ss,raw=seen_prediction(model,normal,images,scales[cat]);del normal
            else:
                # Match deployed parameter flags even under inference_mode.
                # Freezing the head changes the final small batch's FP32 rounding.
                for name,parameter in model.named_parameters():parameter.requires_grad_(original_trainability[name])
                torch.set_num_threads(4);png,ss,raw=unseen_prediction(model,images)
            assert png.shape==(len(rr)*5,448,448)
            current={r['group_folder']:s for r,s in zip(rr,ss)};scores.update(current)
            report={'scores':current,'mask_count':len(png),'seconds':time.time()-t,'checked':bool(ref),'score_string_mismatches':0,'mask_byte_mismatches':0,'mask_pixel_mismatches':0,'different_pixels':0,'max_pixel_difference':0,'max_score_difference':0.}
            for i,r in enumerate(rr):
                g=r['group_folder']
                if ref:
                    report['score_string_mismatches']+=int(ss[i]!=expected[g])
                    report['max_score_difference']=max(report['max_score_difference'],abs(float(ss[i])-float(expected[g])))
                for v in range(5):
                    n=f'predicted_masks/{g}/{v}_mask.png';path=a.output/n;path.parent.mkdir(parents=True,exist_ok=True)
                    buf=io.BytesIO();Image.fromarray(png[i*5+v],mode='L').save(buf,format='PNG');data=buf.getvalue();path.write_bytes(data)
                    if ref:
                        old=ref.read(n);report['mask_byte_mismatches']+=int(data!=old)
                        target=np.asarray(Image.open(io.BytesIO(old)))
                        diff=np.abs(png[i*5+v].astype(np.int16)-target.astype(np.int16))
                        report['mask_pixel_mismatches']+=int(np.any(diff));report['different_pixels']+=int(np.count_nonzero(diff))
                        report['max_pixel_difference']=max(report['max_pixel_difference'],int(diff.max()))
            if a.save_coarse:
                (a.output/'coarse').mkdir(exist_ok=True);np.savez_compressed(a.output/'coarse'/f'{cat}.npz',**raw)
            write_json(catfile,report);results[cat]=report
            print(json.dumps({'category':cat,**{k:v for k,v in report.items() if k!='scores'}}),flush=True)
            del png,raw,images;gc.collect();torch.cuda.empty_cache()
    buf=io.StringIO(newline='');w=csv.writer(buf);w.writerow(['group_folder','anomaly_score'])
    for r in rows:
        if r['group_folder'] in scores:w.writerow([r['group_folder'],scores[r['group_folder']]])
    csvbytes=buf.getvalue().encode();(a.output/'submission.csv').write_bytes(csvbytes)
    archive=a.output/'B06_reproduced.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('submission.csv',csvbytes)
        for path in sorted((a.output/'predicted_masks').rglob('*.png')):z.write(path,path.relative_to(a.output).as_posix())
    summary={'state':'complete','from_raw_images':True,'samples':len(scores),'categories':len(results),'reference_checked':bool(ref),'csv_bytes_identical':csvbytes==ref.read('submission.csv') if ref and len(scores)==2250 else None,'seconds':time.time()-started}
    for key in ['mask_count','score_string_mismatches','mask_byte_mismatches','mask_pixel_mismatches','different_pixels']:summary[key]=sum(r[key] for r in results.values())
    for key in ['max_pixel_difference','max_score_difference']:summary[key]=max(r[key] for r in results.values())
    write_json(a.output/'report.json',summary);write_json(a.output/'status.json',summary);print(json.dumps(summary),flush=True)
    if ref:ref.close()

if __name__=='__main__':main()
