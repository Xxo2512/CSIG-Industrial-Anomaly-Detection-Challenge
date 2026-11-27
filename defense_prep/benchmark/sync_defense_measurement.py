"""Reconcile the completed measurements into the existing defense content draft."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=root/'defense_prep/output'
result=json.loads((out/'B06完整测速_提取结果.json').read_text(encoding='utf-8'))
assert result['state']=='complete' and result['local_backup_verified']
seconds=result['process_seconds'];minutes=result['process_minutes'];speed=result['images_per_second']
ms=result['amortized_ms_per_image'];rss=result['peak_cpu_rss_gib'];allocated=result['peak_cuda_allocated_gib'];reserved=result['peak_cuda_reserved_gib']
pixel_percent=result['changed_mask_pixel_percent'];seen=result['score_and_mask_diagnostics']['seen']

text=f'''推理效率口径与答辩表述
更新日期：2026年10月17日；本次完整测速与本地备份已完成。

本次最终方案的统一实测
硬件为 RTX 4090 24GB，CPU 为 Xeon Gold 6430；PyTorch 2.1.2+cu118、CUDA 11.8，FP32、TF32关闭。
Test B共100类、2250组、11250张图，每组五视图，独立新进程从原图完整运行一次。
完整耗时{seconds:.2f}秒（{minutes:.2f}分钟），平均吞吐{speed:.3f}张/秒。
平均摊销{ms:.2f}ms/图，{result['amortized_seconds_per_five_view_group']:.3f}秒/五视图组。
CPU进程峰值RSS为{rss:.3f}GiB；CUDA峰值allocated为{allocated:.3f}GiB，reserved为{reserved:.3f}GiB。

包含进程启动、依赖导入、模型载入、读图预处理、正常参考库构建、多尺度前向、互参考、
分类和分割后处理、11250张mask导出及ZIP打包。排除安装、下载、哈希校验及后置结果比对。
OS文件缓存没有清空；单次测量不足以估计运行方差、P95或P99。
CUDA allocated/reserved是框架分配器指标，不能等同于整卡峰值占用。
本方案的未见分支依赖同类图像批次，平均摊销时间不能解释为单张独立输入的服务响应延迟。
旧环境为4090 D，本次为4090，不据两次记录直接计算同硬件加速倍数。

结果核对
输出条目完整，CSV 2250组与mask 11250张无缺失、无重名；本地与远程ZIP的SHA256一致，CRC通过。
与原B06提交存在微小数值差异。未见1000组分类分数完全一致；已见分类最大绝对差{seen['max_absolute_score_difference']:.12g}。
全体mask中有{result['changed_mask_pixels']}个像素变化，占{pixel_percent:.6f}%，最大差1个灰度级（0—255）。
差异来源尚未做单因素定位，不能声称逐文件完全一致；本次不重新计算官方隐藏标签综合分。
原入口未启用--reference，其失配计数0不是一致性证据，采用后置独立比对与像素诊断。

建议主讲口径
“最终方案在RTX 4090上从原图完整处理11250张Test B图像，包含参考构建和结果导出，
实测52.18分钟，平均3.59张/秒。峰值CPU RSS约15.44GiB，已分配显存约9.32GiB。
由于未见产品使用批量互参考，278.30毫秒是每图平均摊销时间，单图在线服务延迟需要另行验证。”

历史记录仍保留其原有范围
A02基础网络448输入、batch=1，GPU预热后的前向、热图与评分中位延迟18.69ms/图，
排除读图、预处理和文件输出；它不代表最终多尺度方案的完整时延。
A02批量3750图53.87秒、约69.61图/秒，与单图测试的batch及范围不同。
B02历史任务重新计算6250张已见图，1748.66秒、约3.57图/秒，含旧结果复制与最终导出。
B03-200ep未见分支5000图507.01秒、约9.86图/秒。
B04利用已有缓存新增448互参考343.89秒；B05新增672互参考611.00秒。
B06的58.91秒为缓存分类后处理、mask复制与打包，没有新增GPU前向。
各历史任务的硬件与计时范围不统一，不能相加代替完整方案实测或据此宣称加速比例。
基础网络5.88GiB、训练阶段约6.19GiB的峰值显存均不能代替本次完整推理峰值。
原训练39.55GiB是CPU特征缓存量，也不是本次推理峰值RSS。

详细证据
defense_prep/output/B06完整推理实测报告.txt
defense_prep/output/B06完整测速_提取结果.csv
defense_prep/benchmark/results/20261017/benchmark_full_01/benchmark.json
defense_prep/benchmark/results/20261017/benchmark_full_01/run_01/pixel_score_diagnostic.json
defense_prep/benchmark/results/20261017/local_backup_verification.json
'''
(out/'推理效率口径与答辩表述.txt').write_text(text,encoding='utf-8')

content_path=root/'defense_prep/work/slide_content.json'
slides=json.loads(content_path.read_text(encoding='utf-8'))
assert len(slides)==15 and any(word in slides[9]['title'] for word in ['效率','实测'])
slides[9]['title']='完整方案实测与部署条件'
slides[9]['source']='本次 B06 完整推理实测报告；benchmark.json；worker_metrics.json'
slides[9]['note']='这次在RTX 4090上，从原图完整运行最终B06，覆盖100类、2250组、11250张图。计时包含模型载入、参考库构建、多尺度推理、互相参考、后处理、mask导出和ZIP打包，总计3130.89秒，约52.18分钟，平均每秒3.59张图。CPU进程峰值RSS为15.44GiB，PyTorch峰值已分配显存9.32GiB、保留显存12.93GiB。平均摊销为每图278.30毫秒，但未见分支依赖同类批次互相参考，不能把这个值当作独立单图在线响应延迟。本次为单次新进程测量，操作系统文件缓存没有清空。历史基础网络18.69毫秒属于另一测试范围。'
slides[10]['source']='最终提交代码；本次完整测速与后置数值核对记录'
slides[10]['note']='我们的方案根据已见与未见产品的参考条件使用不同推理策略：已见产品利用正常参考库，未见产品组合重建与原型信息和无标签互相参考，再汇总五视图分数。目前已完成从原图的全量重跑，保留了资源实测和与原提交的数值差异记录。后续进一步补充真实案例和分组评估。谢谢各位老师。'
slides[14]['title']='备份  完整测速与数值一致性'
slides[14]['source']='本次 benchmark.json；archive_comparison.json；pixel_score_diagnostic.json；local_backup_verification.json'
slides[14]['note']='全量测速以新Python进程启动到退出的3130.89秒为准，包含导出和ZIP打包，后置比较在计时结束后执行。代码、配置和权重指纹在运行前后验证，本地结果包与远程SHA256一致。1000组未见分类分数完全一致；已见分类最大绝对差约8.64乘10的负7次方。全部掩码约22.58亿像素中有68589个像素变化，占0.003038%，最大差1个灰度级。逐文件字节比较没有完全通过，差异来源尚未单因素定位。没有隐藏标签，不能重新计算官方分数。278.30毫秒是批次平均摊销，不是独立单图服务延迟。本次没有测P95，OS文件缓存也未清空。'
content_path.write_text(json.dumps(slides,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
total=sum(s['seconds'] for s in slides if not s['appendix'])
lines=['CSIG荣旗科技复赛逐页讲稿','内容底稿，2026-10-17按完整B06测速与数值核对更新',
       f'11页主讲、4页备份，建议主讲合计{total}秒，实际时长待排练。','最终PPT由PPTMaster按已选深蓝工程风格制作。','']
for i,slide in enumerate(slides,1):
    lines.extend([f"第{i}页  {slide['title']}",'备份页，按提问选讲' if slide['appendix'] else f"建议{slide['seconds']}秒",'',slide['note'],'','来源：'+slide['source'],'','--------------------',''])
(out/'逐页讲稿.txt').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps({'updated':['推理效率口径与答辩表述.txt','slide_content.json','逐页讲稿.txt'],'main_talk_seconds':total},ensure_ascii=False))
