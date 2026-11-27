"""Retain the normal hold-out set and other Train files beside benchmark inputs."""
from pathlib import Path,PurePosixPath
import json,time,zipfile,stat,hashlib,shutil
root=Path('/root/autodl-tmp/b06_defense_20261017')
package=root/'b06_reproduction'
normal=json.loads((package/'config/train_normal.json').read_text())
holdout=json.loads((package/'config/val_normal.json').read_text())
used={'/'.join(PurePosixPath(v).parts[-3:]) for r in normal for v in r['views']}
validation={'/'.join(PurePosixPath(v).parts[-3:]):v for r in holdout for v in r['views']}
assert not used.intersection(validation)
deadline=time.monotonic()+3*3600
path=root/'downloads/Train.zip'
while not path.exists():
    if time.monotonic()>deadline:raise TimeoutError('Train ZIP not available')
    time.sleep(1)
# Keep the opened file descriptor alive even if the main pipeline unlinks its downloaded ZIP.
with path.open('rb') as handle,zipfile.ZipFile(handle) as archive:
    selected=[]
    for info in archive.infolist():
        rel=PurePosixPath(info.filename.replace('\\','/'))
        if rel.is_absolute() or '..' in rel.parts or stat.S_ISLNK(info.external_attr>>16):raise RuntimeError('Unsafe Train member')
        if info.is_dir():continue
        suffix='/'.join(rel.parts[-3:])
        if suffix in used:continue
        target=root/'data_root'/validation[suffix] if suffix in validation else root/'data_root/archive_extras/Train'/str(rel)
        target.resolve().relative_to((root/'data_root').resolve())
        selected.append((info,target,suffix in validation))
    needed=sum(info.file_size for info,_,_ in selected)
    if shutil.disk_usage(root).free<needed+1024**3:raise RuntimeError('Insufficient room for Train extras')
    val_count=0;extra_count=0;hashes={}
    for info,target,is_val in selected:
        if target.exists():raise FileExistsError('Extra input already exists: '+str(target))
        content=archive.read(info);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content)
        val_count+=int(is_val);extra_count+=int(not is_val)
        hashes[str(target.relative_to(root/'data_root'))]=hashlib.sha256(content).hexdigest()
    if val_count!=len(validation):raise RuntimeError('Normal hold-out images incomplete')
result={'state':'complete','holdout_images':val_count,'other_retained_files':extra_count,
        'crc_verified':True,'file_sha256':hashes}
(root/'logs/Train_extras_inventory.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='file_sha256'}),flush=True)
