"""Measure the unchanged B06 entry point in a fresh process; verify outputs afterward.

All timing uses time.perf_counter. No input or submission source is modified.
Linux CPU high-water RSS and CUDA allocator peaks are collected after inference.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import runpy
import statistics
import subprocess
import sys
import time
import traceback
import zipfile


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def verify_sources(package):
    manifest=read_json(package/'transfer_manifest.json')
    failed=[rel for rel,expected in manifest.items()
            if not (package/rel).is_file() or sha256(package/rel)!=expected['sha256']]
    if failed:raise RuntimeError('Package fingerprint mismatch: '+', '.join(failed))
    return manifest


def compare_archives(reference,produced):
    result={'comparison_scope':'ZIP entry names and decompressed bytes; ZIP container metadata may differ',
            'missing_entries':[],'unexpected_entries':[],'different_entries':0,'different_examples':[]}
    with zipfile.ZipFile(reference) as ref,zipfile.ZipFile(produced) as new:
        rn=ref.namelist();nn=new.namelist()
        if len(rn)!=len(set(rn)) or len(nn)!=len(set(nn)):
            raise RuntimeError('Duplicate ZIP entries are not accepted')
        result['missing_entries']=sorted(set(rn)-set(nn))
        result['unexpected_entries']=sorted(set(nn)-set(rn))
        for name in sorted(set(rn)&set(nn)):
            if ref.read(name)!=new.read(name):
                result['different_entries']+=1
                if len(result['different_examples'])<20:result['different_examples'].append(name)
        result['csv_bytes_identical']=ref.read('submission.csv')==new.read('submission.csv')
        result['mask_entries']=sum(n.endswith('.png') for n in nn)
        result['csv_rows']=len(list(csv.DictReader(io.StringIO(new.read('submission.csv').decode('utf-8-sig')))))
    result['all_entry_contents_identical']=not(result['missing_entries'] or result['unexpected_entries'] or result['different_entries'])
    return result


def worker(config_path):
    config=read_json(config_path)
    package=Path(config['package'])
    os.chdir(package)
    sys.path.insert(0,str(package))
    sys.argv=[str(package/'run.py'),'--data-root',config['data_root'],
              '--checkpoint',str(package/'weights/model_epoch_200.pt'),
              '--output',config['prediction_output']]
    metrics={'worker_argv':sys.argv,'state':'running'}
    started=time.perf_counter()
    exit_code=0
    try:
        runpy.run_path(str(package/'run.py'),run_name='__main__')
        metrics['entry_point_wall_seconds']=time.perf_counter()-started
        metrics['state']='complete'
    except BaseException:
        metrics['state']='failed'
        traceback.print_exc()
        exit_code=1
    finally:
        try:
            import resource
            usage=resource.getrusage(resource.RUSAGE_SELF)
            metrics['peak_process_rss_bytes']=usage.ru_maxrss*1024 if sys.platform.startswith('linux') else usage.ru_maxrss
            metrics['cpu_user_seconds']=usage.ru_utime
            metrics['cpu_system_seconds']=usage.ru_stime
        except ImportError:
            metrics['peak_process_rss_bytes']=None
        torch=sys.modules.get('torch')
        if torch is not None:
            metrics['torch_version']=torch.__version__
            metrics['cuda_version']=torch.version.cuda
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
                metrics['gpu_name']=torch.cuda.get_device_name()
                metrics['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated()
                metrics['peak_cuda_reserved_bytes']=torch.cuda.max_memory_reserved()
                metrics['gpu_total_memory_bytes']=torch.cuda.get_device_properties(0).total_memory
        metrics['python']=sys.version
        metrics['platform']=platform.platform()
        write_json(config['worker_metrics'],metrics)
    return exit_code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:return worker(args.worker)
    if args.data_root is None or args.output is None:parser.error('--data-root and --output are required')
    if not 1<=args.repeats<=5:parser.error('--repeats must be between 1 and 5')
    package=args.package.resolve();data=args.data_root.resolve();output=args.output.resolve()
    if output.exists():raise FileExistsError('Use a fresh benchmark output directory')
    output.mkdir(parents=True)
    report={'state':'preflight','measurement_scope':'Fresh-process full B06 batch inference including startup, reference construction, outputs and ZIP; no download/install/hash/comparison time',
            'single_image_service_latency_measured':False,'os_file_cache_flushed':False,
            'resource_scope':'CPU process peak RSS; CUDA allocator allocated/reserved peaks; CUDA context and other processes excluded from allocator peaks',
            'package':str(package),'data_root':str(data),'runs':[]}
    write_json(output/'benchmark.json',report)
    manifest=verify_sources(package)
    write_json(output/'package_fingerprints.json',manifest)
    machine={'python':sys.version,'platform':platform.platform(),'logical_cpus_os':os.cpu_count(),
             'cpu_affinity_count':len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None}
    if Path('/proc/cpuinfo').exists():
        machine['cpu_models']=sorted({line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')})
    for key,source in [('cgroup_memory_max','/sys/fs/cgroup/memory.max'),('cgroup_cpu_max','/sys/fs/cgroup/cpu.max'),
                       ('os_release','/etc/os-release')]:
        if Path(source).exists():machine[key]=Path(source).read_text().strip()
    write_json(output/'machine_environment.json',machine)
    train=read_json(package/'config/train_normal.json');test=read_json(package/'config/test_b_unlabeled.json')
    missing=[v for rows in [train,test] for r in rows for v in r['views'] if not (data/v).is_file()]
    if missing:raise FileNotFoundError(f'{len(missing)} input images missing, examples: {missing[:5]}')
    report['expected']={'groups':len(test),'images':sum(len(r['views']) for r in test),'categories':len({r['category'] for r in test})}
    try:
        env=subprocess.run(['nvidia-smi','--query-gpu=index,name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True,check=True)
        (output/'gpu_environment.txt').write_text(env.stdout,encoding='utf-8')
    except (OSError,subprocess.CalledProcessError) as exc:
        (output/'gpu_environment.txt').write_text(type(exc).__name__,encoding='utf-8')
    for index in range(1,args.repeats+1):
        run_dir=output/f'run_{index:02d}';run_dir.mkdir()
        config={'package':str(package),'data_root':str(data),'prediction_output':str(run_dir/'prediction'),
                'worker_metrics':str(run_dir/'worker_metrics.json')}
        write_json(run_dir/'workload.json',config)
        report['state']='running';report['active_run']=index
        write_json(output/'benchmark.json',report)
        print(json.dumps({'state':'starting','run':index,'scope':'full 100 categories, no resume or cached predictions'}),flush=True)
        started=time.perf_counter()
        with (run_dir/'inference.log').open('w',encoding='utf-8') as log:
            child=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(run_dir/'workload.json')],stdout=log,stderr=subprocess.STDOUT)
        elapsed=time.perf_counter()-started
        item={'run':index,'returncode':child.returncode,'process_wall_seconds':elapsed,
              'repeat_kind':'fresh Python process; OS file cache uncontrolled'}
        if child.returncode:
            report['state']='failed';report['runs'].append(item);write_json(output/'benchmark.json',report)
            raise RuntimeError('Inference failed; see '+str(run_dir/'inference.log'))
        native=read_json(run_dir/'prediction/report.json')
        valid=(native['state']=='complete' and native['samples']==report['expected']['groups'] and
               native['categories']==report['expected']['categories'] and native['mask_count']==report['expected']['images'] and
               native['reference_checked'] is False)
        if not valid:raise RuntimeError('Full-run completion contract failed')
        item['worker_metrics']=read_json(run_dir/'worker_metrics.json')
        item['original_report']=native
        item['images_per_second']=report['expected']['images']/elapsed
        item['amortized_ms_per_image']=elapsed*1000/report['expected']['images']
        item['amortized_seconds_per_five_view_group']=elapsed/report['expected']['groups']
        # Verification is explicitly outside the measured process interval.
        comparison=compare_archives(package/'reference/B06_UnseenClassification_TestB.zip',run_dir/'prediction/B06_reproduced.zip')
        write_json(run_dir/'archive_comparison.json',comparison)
        item['output_matches_reference']=comparison['all_entry_contents_identical']
        report['runs'].append(item)
        write_json(output/'benchmark.json',report)
        print(json.dumps({'run':index,'seconds':elapsed,'images_per_second':item['images_per_second'],
                          'reference_match':item['output_matches_reference']}),flush=True)
    verify_sources(package)
    report['state']='complete'
    report['all_runs_match_reference']=all(r['output_matches_reference'] for r in report['runs'])
    times=[r['process_wall_seconds'] for r in report['runs']]
    report['process_seconds_summary']={'count':len(times),'min':min(times),'median':statistics.median(times),'max':max(times)}
    write_json(output/'benchmark.json',report)
    return 0


if __name__=='__main__':raise SystemExit(main())
