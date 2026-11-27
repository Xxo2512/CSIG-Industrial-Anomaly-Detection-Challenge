"""Compare scores and decoded masks after (and outside) benchmark timing."""
import argparse,csv,io,json,zipfile
from pathlib import Path
import numpy as np
from PIL import Image

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--produced',type=Path,required=True)
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    seen={r['category'] for r in json.loads((a.package/'config/train_normal.json').read_text())}
    def branch(group):return 'seen' if group.split('/')[0] in seen else 'unseen'
    result={k:{'groups':0,'different_score_strings':0,'different_score_values':0,'max_absolute_score_difference':0.,
               'masks':0,'different_mask_bytes':0,'different_mask_pixels':0,'changed_pixels':0,'pixels':0,
               'max_absolute_mask_difference':0,'sum_absolute_mask_difference':0} for k in ['seen','unseen']}
    examples=[]
    with zipfile.ZipFile(a.reference) as ref,zipfile.ZipFile(a.produced) as new:
        old_scores={r['group_folder']:r['anomaly_score'] for r in csv.DictReader(io.StringIO(ref.read('submission.csv').decode('utf-8-sig')))}
        new_scores={r['group_folder']:r['anomaly_score'] for r in csv.DictReader(io.StringIO(new.read('submission.csv').decode('utf-8-sig')))}
        if set(old_scores)!=set(new_scores):raise RuntimeError('CSV groups differ')
        if set(ref.namelist())!=set(new.namelist()):raise RuntimeError('ZIP entries differ')
        for group,old in old_scores.items():
            current=new_scores[group];r=result[branch(group)];r['groups']+=1
            diff=abs(float(old)-float(current))
            r['different_score_strings']+=int(old!=current)
            r['different_score_values']+=int(diff!=0)
            r['max_absolute_score_difference']=max(r['max_absolute_score_difference'],diff)
        for name in ref.namelist():
            if not name.endswith('.png'):continue
            group='/'.join(name.split('/')[1:3]);r=result[branch(group)];r['masks']+=1
            old=ref.read(name);current=new.read(name)
            if old==current:
                r['pixels']+=448*448
                continue
            r['different_mask_bytes']+=1
            left=np.asarray(Image.open(io.BytesIO(old))).astype(np.int16)
            right=np.asarray(Image.open(io.BytesIO(current))).astype(np.int16)
            if left.shape!=right.shape:raise RuntimeError('Mask shape differs: '+name)
            d=np.abs(left-right);count=int(np.count_nonzero(d));largest=int(d.max())
            r['pixels']+=d.size;r['different_mask_pixels']+=int(count>0);r['changed_pixels']+=count
            r['max_absolute_mask_difference']=max(r['max_absolute_mask_difference'],largest)
            r['sum_absolute_mask_difference']+=int(d.sum())
            if len(examples)<20:examples.append({'name':name,'changed_pixels':count,'max_absolute_mask_difference':largest})
    for r in result.values():
        r['fraction_of_pixels_changed']=r['changed_pixels']/r['pixels']
        r['mean_absolute_mask_difference_0_to_255']=r['sum_absolute_mask_difference']/r['pixels']
    a.output.write_text(json.dumps({'scope':'Post-run diagnostic, excluded from benchmark timing','branches':result,'examples':examples},indent=2))
    print(a.output)

if __name__=='__main__':main()
