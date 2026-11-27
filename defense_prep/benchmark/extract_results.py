"""Validate the local backup and export the actual measured results."""
import csv,hashlib,io,json,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'defense_prep/benchmark/results/20261017'
OUT=ROOT/'defense_prep/output'
EXPECTED={
    'b06_benchmark_evidence.zip':'12ff8f104b90ee42c4c57e34e9c1a150782f78074468208130bae604671b0371',
    'B06_reproduced.zip':'a53e97cfc26c772e2c04213eff2349f57bbbbf7ebdf7d19343570b46b6fd59cf'}

def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8*1024**2),b''):value.update(part)
    return value.hexdigest()

def main():
    audit={'remote_local_sha256_match':{},'archive_crc_ok':{}}
    for name,expected in EXPECTED.items():
        path=BASE/name;actual=digest(path)
        assert actual==expected,f'Backup hash mismatch: {name}'
        audit['remote_local_sha256_match'][name]={'sha256':actual,'bytes':path.stat().st_size,'match':True}
        with zipfile.ZipFile(path) as archive:assert archive.testzip() is None
        audit['archive_crc_ok'][name]=True
    report=json.loads((BASE/'benchmark_full_01/benchmark.json').read_text())
    assert report['state']=='complete' and len(report['runs'])==1
    run=report['runs'][0];native=run['original_report'];m=run['worker_metrics']
    assert run['returncode']==0 and native['categories']==100 and native['samples']==2250 and native['mask_count']==11250
    manifests=json.loads((ROOT/'config/test_b_unlabeled.json').read_text())
    groups={row['group_folder'] for row in manifests}
    expected_names={'submission.csv'}|{f'predicted_masks/{group}/{view}_mask.png' for group in groups for view in range(5)}
    with zipfile.ZipFile(BASE/'B06_reproduced.zip') as archive:
        names=archive.namelist();assert len(names)==len(set(names)) and set(names)==expected_names
        rows=list(csv.DictReader(io.StringIO(archive.read('submission.csv').decode('utf-8-sig'))))
        assert len(rows)==2250 and {r['group_folder'] for r in rows}==groups
    fingerprints=json.loads((BASE/'benchmark_full_01/package_fingerprints.json').read_text())
    for rel,value in fingerprints.items():assert digest(ROOT/rel)==value['sha256'],'Frozen source changed: '+rel
    audit.update({'frozen_local_sources_verified':len(fingerprints),'csv_groups':2250,'mask_images':11250,'categories':100,
                  'archive_entries':len(names),'no_missing_or_duplicate_outputs':True})
    diagnostic=json.loads((BASE/'benchmark_full_01/run_01/pixel_score_diagnostic.json').read_text())['branches']
    changed=sum(v['changed_pixels'] for v in diagnostic.values());pixels=sum(v['pixels'] for v in diagnostic.values())
    result={'state':'complete','scope':report['measurement_scope'],'gpu':m['gpu_name'],'groups':2250,'images':11250,'categories':100,
        'process_seconds':run['process_wall_seconds'],'process_minutes':run['process_wall_seconds']/60,
        'images_per_second':run['images_per_second'],'amortized_ms_per_image':run['amortized_ms_per_image'],
        'amortized_seconds_per_five_view_group':run['amortized_seconds_per_five_view_group'],
        'peak_cpu_rss_gib':m['peak_process_rss_bytes']/1024**3,
        'peak_cuda_allocated_gib':m['peak_cuda_allocated_bytes']/1024**3,'peak_cuda_reserved_gib':m['peak_cuda_reserved_bytes']/1024**3,
        'byte_identical_to_original':run['output_matches_reference'],'changed_mask_pixels':changed,'total_mask_pixels':pixels,
        'changed_mask_pixel_percent':100*changed/pixels,'max_mask_gray_level_difference':max(v['max_absolute_mask_difference'] for v in diagnostic.values()),
        'score_and_mask_diagnostics':diagnostic,'independent_single_image_latency_measured':False,'repeat_count':1,
        'os_file_cache_flushed':False,'local_backup_verified':True}
    (BASE/'local_backup_verification.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'B06完整测速_提取结果.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    values=[('完整任务耗时',result['process_seconds'],'秒','包括启动、原图处理、参考构建、推理、后处理、PNG导出及ZIP打包'),
        ('完整任务耗时',result['process_minutes'],'分钟','单次新进程实测，未清空操作系统文件缓存'),
        ('平均吞吐',result['images_per_second'],'张/秒','11250张图/完整任务时间'),
        ('平均摊销',result['amortized_ms_per_image'],'ms/张','不代表独立单图在线延迟'),
        ('五视图组平均摊销',result['amortized_seconds_per_five_view_group'],'秒/组','2250组，每组五视图'),
        ('CPU进程峰值RSS',result['peak_cpu_rss_gib'],'GiB','Linux进程高水位RSS'),
        ('CUDA峰值allocated',result['peak_cuda_allocated_gib'],'GiB','PyTorch allocator，不含CUDA context及其他进程'),
        ('CUDA峰值reserved',result['peak_cuda_reserved_gib'],'GiB','PyTorch allocator，不含CUDA context及其他进程'),
        ('掩码变化像素比例',result['changed_mask_pixel_percent'],'%','相对历史B06提交，后置解码像素比较'),
        ('掩码最大灰度差',result['max_mask_gray_level_difference'],'灰度级','范围0—255')]
    with (OUT/'B06完整测速_提取结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['指标','数值','单位','说明']);writer.writerows(values)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
