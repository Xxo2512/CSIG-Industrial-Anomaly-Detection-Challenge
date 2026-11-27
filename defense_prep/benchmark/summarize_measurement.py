"""Produce a Chinese defense-ready report from actual benchmark evidence."""
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('evidence_dir',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();base=a.evidence_dir
    report=json.loads((base/'benchmark_full_01/benchmark.json').read_text(encoding='utf-8'))
    if report['state']!='complete':raise RuntimeError('Benchmark has not completed; do not issue a final report')
    env=json.loads((base/'benchmark_full_01/machine_environment.json').read_text(encoding='utf-8'))
    expected=report['expected'];lines=['B06 最终方案全量推理实测','',
        f"数据范围：Test B {expected['categories']} 类、{expected['groups']} 组、{expected['images']} 张图；每组五视图。",
        f"独立新进程运行次数：{len(report['runs'])}。操作系统文件缓存未清空。",'']
    for run in report['runs']:
        m=run['worker_metrics'];seconds=run['process_wall_seconds']
        lines.extend([f"第 {run['run']} 次运行",f"完整任务耗时：{seconds:.2f} 秒（{seconds/60:.2f} 分钟）。",
            f"平均吞吐：{run['images_per_second']:.3f} 张/秒。",
            f"平均摊销：{run['amortized_ms_per_image']:.2f} ms/张；{run['amortized_seconds_per_five_view_group']:.3f} 秒/五视图组。",
            f"进程峰值 RSS：{m['peak_process_rss_bytes']/1024**3:.3f} GiB。",
            f"PyTorch 峰值 allocated：{m['peak_cuda_allocated_bytes']/1024**3:.3f} GiB；reserved：{m['peak_cuda_reserved_bytes']/1024**3:.3f} GiB。",
            f"GPU：{m['gpu_name']}；PyTorch：{m['torch_version']}；CUDA：{m['cuda_version']}。",
            '与历史 B06 提交的解压后逐文件字节比较：'+('全部一致。' if run['output_matches_reference'] else '存在差异，不能声明完全一致；详见 archive_comparison.json 和进一步的像素/数值诊断。'),''])
        run_dir=base/'benchmark_full_01'/f"run_{run['run']:02d}"
        comparison=json.loads((run_dir/'archive_comparison.json').read_text(encoding='utf-8'))
        lines.extend(['实际后置结果核对',
            f"输出 CSV {comparison['csv_rows']} 组、mask {comparison['mask_entries']} 张；缺失条目 {len(comparison['missing_entries'])}，额外条目 {len(comparison['unexpected_entries'])}。",
            f"与历史提交字节不同的条目共 {comparison['different_entries']} 个（包含 CSV）。"])
        diagnostic=run_dir/'pixel_score_diagnostic.json'
        if diagnostic.exists():
            branches=json.loads(diagnostic.read_text(encoding='utf-8'))['branches']
            changed=sum(v['changed_pixels'] for v in branches.values());pixels=sum(v['pixels'] for v in branches.values())
            maximum=max(v['max_absolute_mask_difference'] for v in branches.values())
            lines.append(f"全体 mask 共 {pixels} 个像素，其中 {changed} 个像素变化，占 {changed/pixels*100:.6f}%；最大差 {maximum} 个灰度级（0—255）。")
            for key,label in [('seen','已见'),('unseen','未见')]:
                value=branches[key]
                lines.append(f"{label}类别：{value['groups']} 组中 {value['different_score_values']} 组分类分数数值变化，最大绝对差 {value['max_absolute_score_difference']:.12g}；{value['masks']} 张 mask 中 {value['different_mask_pixels']} 张有像素变化，共 {value['changed_pixels']} 个像素。")
            lines.append('本次重跑存在微小数值差异，差异来源尚未做单因素定位；不能仅凭硬件更换就确定原因，也不能声称逐文件完全一致。')
        lines.extend(['原始入口未启用 --reference，因此其 report.json 中失配计数为0不构成一致性证据；以上以后置独立比对为准。',''])
    lines.extend(['计时范围',
        '包含进程启动、依赖导入、模型载入、原图读取与处理、参考库构建、多尺度前向、互参考计算、分类与分割后处理、mask 输出和 ZIP 打包。',
        '不包含安装、下载、哈希校验和事后结果比对。记录资源峰值所需的少量进程退出前开销包含在总时间内。',
        '摊销时间是该批次任务的平均值，不能作为单张独立在线输入的响应延迟；本次没有测单图服务延迟或 P95。',
        'GPU allocated/reserved 是框架分配器指标，不包含 CUDA context 和其他进程；CPU RSS 是该进程峰值。','',
        '环境与完整性',f"CPU：{'; '.join(env.get('cpu_models',[]))}。",
        f"进程 CPU affinity 覆盖 {env.get('cpu_affinity_count')} 个逻辑 CPU；cgroup cpu.max={env.get('cgroup_cpu_max','未记录')}。",
        f"cgroup 内存上限：{env.get('cgroup_memory_max','未记录')} 字节。",
        '核心代码、配置、权重及历史提交包均进行运行前后 SHA256 校验。数据下载包 SHA256 和提取成员 CRC 记录在 logs 中。',
        '本次重跑用于复现验证与资源实测，未取得隐藏标签，不能重新计算官方准确率或综合分。','',
        '原始证据：benchmark_full_01/benchmark.json；run_01/worker_metrics.json；run_01/archive_comparison.json；run_01/inference.log。'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(a.output)

if __name__=='__main__':main()
