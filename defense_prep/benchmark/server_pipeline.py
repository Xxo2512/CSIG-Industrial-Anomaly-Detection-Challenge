"""Isolated server data preparation and full-run benchmark supervisor."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zipfile

ROOT=Path('/root/autodl-tmp/b06_defense_20261017').resolve()
PACKAGE=ROOT/'b06_reproduction'
STATUS=ROOT/'logs/pipeline_status.json'
state={'state':'starting','completed_datasets':[],'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}

def update(**values):
    state.update(values)
    state['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    temp=STATUS.with_suffix('.tmp')
    temp.write_text(json.dumps(state,ensure_ascii=False,indent=2))
    temp.replace(STATUS)
    print(json.dumps(values,ensure_ascii=False),flush=True)

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()

def safe_members(archive):
    members=archive.infolist()
    for info in members:
        p=PurePosixPath(info.filename.replace('\\','/'))
        mode=info.external_attr>>16
        if p.is_absolute() or '..' in p.parts or stat.S_ISLNK(mode):
            raise RuntimeError('Unsafe ZIP member')
    return members

def prepare_package():
    update(state='verifying_package')
    with zipfile.ZipFile(ROOT/'b06_inference_transfer.zip') as archive:
        safe_members(archive)
        if PACKAGE.exists():raise FileExistsError('Package directory already exists')
        archive.extractall(ROOT)
    manifest=json.loads((PACKAGE/'transfer_manifest.json').read_text())
    for rel,expected in manifest.items():
        if digest(PACKAGE/rel)!=expected['sha256']:raise RuntimeError('Source hash mismatch: '+rel)
    shutil.copy2(ROOT/'tools/measure_b06.py',ROOT/'tools/measure_b06_deployed.py')
    (ROOT/'logs/package_verified.json').write_text(json.dumps({'files':len(manifest),'all_sha256_match':True},indent=2))
    import numpy,PIL,torch
    versions={'numpy':numpy.__version__,'Pillow':PIL.__version__,'torch':torch.__version__,'cuda':torch.version.cuda}
    if versions['torch']!='2.1.2+cu118':raise RuntimeError('Unexpected PyTorch version: '+versions['torch'])
    if versions['numpy']!='1.26.4' or versions['Pillow']!='10.3.0':
        update(state='installing_pinned_dependencies',environment=versions)
        subprocess.run([sys.executable,'-m','pip','install','-r',str(PACKAGE/'requirements.txt')],check=True)
    # Check imports in a separate process after any dependency installation.
    subprocess.run([sys.executable,'-c','import run; import numpy,PIL; print(numpy.__version__,PIL.__version__)'],cwd=PACKAGE,check=True)
    update(environment=versions,package_files_verified=len(manifest))

def extract_selected(name,manifest_name,prefix):
    path=ROOT/'downloads'/f'{name}.zip'
    rows=json.loads((PACKAGE/'config'/manifest_name).read_text())
    required={view for row in rows for view in row['views']}
    by_suffix={'/'.join(PurePosixPath(view).parts[-3:]):view for view in required}
    if len(by_suffix)!=len(required):raise RuntimeError('Manifest suffix collision')
    update(state='extracting',active_dataset=name,zip_bytes=path.stat().st_size)
    archive_hash=digest(path)
    with zipfile.ZipFile(path) as archive:
        infos=safe_members(archive)
        selected={}
        for info in infos:
            suffix='/'.join(PurePosixPath(info.filename.replace('\\','/')).parts[-3:])
            if suffix in by_suffix:
                target=by_suffix[suffix]
                if target in selected:raise RuntimeError('Ambiguous image member: '+target)
                selected[target]=info
        if set(selected)!=required:raise RuntimeError(f'{name}: required images missing: {len(required-set(selected))}')
        needed=sum(info.file_size for info in selected.values())
        if shutil.disk_usage(ROOT).free<needed+1024**3:raise RuntimeError('Insufficient disk space for verified extraction')
        image_hash=hashlib.sha256()
        for index,(rel,info) in enumerate(sorted(selected.items()),1):
            target=(ROOT/'data_root'/rel).resolve()
            target.relative_to(ROOT/'data_root')
            target.parent.mkdir(parents=True,exist_ok=True)
            content=archive.read(info)  # ZIP CRC is checked here for every selected image.
            if len(content)!=info.file_size:raise RuntimeError('Truncated image: '+rel)
            target.write_bytes(content)
            image_hash.update(rel.encode());image_hash.update(hashlib.sha256(content).digest())
            if index%500==0:update(extracted_images=index,total_images=len(required))
        inventory={'dataset':name,'archive_sha256':archive_hash,'archive_bytes':path.stat().st_size,
                   'manifest_images':len(required),'extracted_bytes':needed,'selected_members_crc_verified':True,
                   'ordered_image_hashes_sha256':image_hash.hexdigest(),'first_members':[i.filename for i in infos[:5]],
                   'retention':'Required image files retained; downloaded ZIP removed after verified extraction to conserve 50 GiB disk'}
    (ROOT/'logs'/f'{name}_inventory.json').write_text(json.dumps(inventory,indent=2))
    # Only this pipeline's own downloaded ZIP, never an external source or directory.
    if path.resolve()!=ROOT/'downloads'/f'{name}.zip':raise RuntimeError('Unexpected cleanup path')
    path.unlink()
    state['completed_datasets'].append(name)
    update(state='waiting_for_downloads',active_dataset=None,free_gib=shutil.disk_usage(ROOT).free/1024**3)

def main():
    prepare_package()
    pending={'Train':('train_normal.json','train_raw'),'Test_B':('test_b_unlabeled.json','test_b_raw')}
    deadline=time.monotonic()+3*3600
    while pending:
        for name,(manifest,prefix) in list(pending.items()):
            path=ROOT/'downloads'/f'{name}.zip'
            # ossutil moves .temp to final name after completion; test the central directory too.
            if path.exists() and zipfile.is_zipfile(path):
                extract_selected(name,manifest,prefix)
                del pending[name]
        if pending:
            if time.monotonic()>deadline:raise TimeoutError('Dataset download did not complete within 3 hours')
            failures=[]
            for name in pending:
                log=ROOT/'private'/f'{name}_download.log'
                tail=log.read_text(errors='replace')[-3000:] if log.exists() else ''
                if any(word in tail for word in ['SecurityTokenExpired','InvalidAccessKeyId','InvalidSecurityToken','SignatureDoesNotMatch']):
                    failures.append(name)
            if failures:raise RuntimeError('Download credentials expired or invalid for '+','.join(failures))
            update(state='waiting_for_downloads',pending_datasets=list(pending),free_gib=shutil.disk_usage(ROOT).free/1024**3)
            time.sleep(30)
    update(state='benchmark_running')
    command=[sys.executable,'-u',str(ROOT/'tools/measure_b06_deployed.py'),'--package',str(PACKAGE),
             '--data-root',str(ROOT/'data_root'),'--output',str(ROOT/'benchmark_full_01'),'--repeats','1']
    result=subprocess.run(command,cwd=PACKAGE)
    if result.returncode:raise RuntimeError('Benchmark process failed; inspect inference.log')
    benchmark=json.loads((ROOT/'benchmark_full_01/benchmark.json').read_text())
    update(state='complete',all_runs_match_reference=benchmark['all_runs_match_reference'],
           process_seconds_summary=benchmark['process_seconds_summary'])

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        update(state='failed',error_type=type(exc).__name__,error=str(exc))
        traceback.print_exc()
        raise
