import json
from pathlib import Path
from html import escape

ROOT = Path(__file__).parent / 'dist'
lanes = [
('train','01 · 正常样本训练','#3564a0',[
('正常训练图','50 类 × 18 件产品 × 5 视图 = 4500 张图','每张 PNG 转成 RGB；五视图展开为单图训练。最终检测头只用正常图训练。另有 500 张正常留出图，不参与此训练入口的参数学习。','traininput'),
('预处理','统一图像尺寸与像素表达','整图双三次缩放到 448×448，像素除以 255，再按固定均值、标准差标准化，排列成 [B,3,448,448]。','standardize'),
('冻结 DINOv2','用通用视觉模型描述正常外观','ViT-B/14 将图像切成 14×14 patch；保留第 3—10 层的空间 token。每层 [B,1024,768]；不更新骨干参数。','selectlayers'),
('融合并缓存特征','避免每轮重复提取同一批特征','八层全部平均得 X；前四层平均得 F¹，后四层平均得 F²。缓存 [4500,3,1024,768]，约 39.55 GiB。','cache'),
('提取 6 个动态原型','从当前正常图总结少量代表性特征','六个可学习查询向量通过交叉注意力读取 X，得到当前图像的 P=[B,6,768]。原型是随输入变化的特征，不是六种人工定义的缺陷或产品。','proto'),
('瓶颈 MLP + 8 层解码','用原型指导重建正常特征','X 经 768→3072→768 的 MLP 适配；解码器以图像状态为查询、P 为键和值。八层顺序处理；各层输出反序后分两组平均，得 F̃¹、F̃²。','decode'),
('计算联合训练损失','让正常特征易于重建、原型覆盖正常模式','L=Lrec+0.2 Lgather。Lrec 是两组特征展平后的余弦差异；Lgather 让每个 X patch 靠近至少一个动态原型。编码特征作为固定目标。','loss'),
('反向传播与参数更新','联合学习整个 INP 检测头','重建分支按困难位置放大梯度，随后梯度裁剪、StableAdamW 更新。原型提取、MLP、解码器一起学习；DINOv2 冻结。200 轮，共 56200 次更新。','optim'),
('保存第 200 轮检测头','两种推理模式共用训练结果','已见与未见类别使用相同的正常训练模型。未见测试产品不参与模型参数训练。正常参考检索及互参考模块不通过这个损失学习参数。','export'),
],[
'读取单图 → RGB 像素',
'缩放与标准化 → [B,3,448,448]',
'取 8 层 → 每层 32×32 个 768 维特征',
'按 batch 取出 X、F¹、F²；X 送入原型提取',
'P 指导解码；X 另经 MLP 成为解码初始状态',
'F̃¹/F̃² 对比缓存目标 F¹/F²；X 与 P 算聚合损失',
'标量损失 L → 反传梯度',
'重复取 batch、前向、反传；完成 200 轮',
]),
('seen','02 · 已见类别推理','#17634d',[
('已见测试产品 + 正常参考图','测试：50 类 × 25 件 × 5 图 = 6250 图','测试产品每件 5 视图。参考是训练集中同类别的 18 件正常产品；参考图与测试图均按相机编号分别组织，不跨相机混用参考库。','normal'),
('预处理 + 冻结 DINOv2','查询图与参考图使用相同特征定义','定位使用 448 与 896 两尺度，特征网格分别为 32×32、64×64；每尺度保留八层并形成两组 F¹/F²。评分另外运行一次完整的 448 INP 前向。','fuse'),
('正常参考最近邻比较','定位支路：找不到正常样板的位置更可疑','对每个查询 patch，在同类、同相机的 18 张正常图所有 patch 中找最相似特征。每层组独立匹配，d=(1−最大余弦相似度)/2，再平均两组距离。','nearest'),
('两尺度定位图标定与融合','统一尺度量级，生成最终定位图 M','将 32×32 / 64×64 距离图分别双线性插值到 448×448；乘对应类别和尺度的固定系数并截断到 [0,1]，然后各占 0.5 相加。系数不是异常概率。','seenmap'),
('定位输出：每件 5 张 PNG','灰度值越大，表示该位置越可疑','每视图 PNG=round(255√M)，大小 448×448，8 位单通道。平方根是输出数值变换，不是重新检测，也不是将 255 开平方。此定位图不参与下方产品评分。','pngseen'),
('独立评分支路：INP 重建','读取上方 DINO 的 448 输入路径','使用训练好的检测头：提取动态原型、MLP 适配、八层原型引导解码，得到两组重建特征。此支路独立于正常参考检索图。','decode'),
('计算 448 重建误差热图','比较输入特征与重建特征是否一致','每个 patch 计算两组 (1−cos(F,F̃))/2 并平均，再插值到 448×448。这是评分的来源，不是最终提交的定位 PNG。','rec'),
('产品异常评分','突出局部缺陷，并合并五个视图','每张浮点重建热图取最高 1% 的 2007 个像素均值；一件产品取五个视图得分的最大值。不做类别内排名。','topseen'),
('打包结果','每产品：5 张定位 PNG + 1 个分数','产品异常分数写入 CSV，与前面正常参考支路的 PNG 一起提交。两支只在输出打包时汇合，分数不反过来修改定位热图。','export'),
],[
'查询图与正常参考图 → 对应尺寸的标准化张量',
'定位支路：448/896 的两组查询特征 + 正常特征库',
'两组距离取平均 → 每尺度一张粗网格异常图',
'每视图最终浮点 M∈[0,1] → √M × 255 并取整',
None,
'重建 F̃¹/F̃²；原始 F¹/F² 作为比较目标',
'每视图一张 448×448 浮点重建图',
'五视图 top 1% 均值的最大值 → CSV 分数',
]),
('unseen','03 · 未见类别推理','#a56831',[
('未见类别整批产品','50 类 × 20 件 × 5 图 = 5000 图','每次组织同类别 20 件产品；各相机分别比较。没有该新品种的已标注正常参考库；测试批次可能同时包含正常图和缺陷图。','group'),
('预处理 + 冻结 DINOv2','同时提取 448 与 672 两尺度特征','特征网格分别为 32×32、48×48；每尺度得到 X 与 F¹/F²。两条异常证据支路读取同一批产品，网络参数不在测试时更新。','fuse'),
('INP：自身正常特征重建','基础证据支路：观察本图重建差异','在 448、672 上分别计算重建误差图 R448、R672；448 上还取 X 到最近动态原型的余弦距离图 P448。均插值到 448×448。','base'),
('基础异常图 B','结合重建误差与原型距离','B=0.375R448+0.375R672+0.25P448。不是四张图各占 1/4；最终配方没有使用 672 的原型距离图。B 也为互参考标定提供量级锚点。','base'),
('另一支：同类、同相机互参考','每个查询图排除自己，参考其余 19 张','两组层特征分别计算；既用原始单 patch 特征 r=1，也用 3×3 邻域均值特征 r=3。每个查询 patch 到每张参考图独立找最近 patch，留下 19 个距离。','pair'),
('参考距离排序与区间融合','同时保留近参考和较远参考的证据','19 个距离升序排序：低区间取第 1—6 名，高区间取第 12—18 名求均值。先平均两组层特征，再把 r1低/r1高/r3低/r3高四项等权融合；448、672 各做一次。','interval'),
('互参考量级标定与尺度融合','对齐基础图 B，防止量级支配融合','每个类别，aS=clip(q99.5(B)/max(q99.5(TS),ε),0.25,4)。两尺度图先插值到 448，再乘系数并截断；T=0.5clip(a448T448)+0.5clip(a672T672)。','align'),
('最终浮点热图 M','基础证据占 20%，批次互参考占 80%','M=clip(0.2B+0.8T,0,1)。互参考利用整批同款共性，但重复缺陷仍可能污染参考；这些融合权重是固定实验配方，不是在测试时学习的。','final'),
('定位 + 产品异常评分','同一张 M 同时供给两个输出','定位：每视图 round(255M)，不取平方根。评分：每视图最高 0.1% 即 200 像素均值，取五视图最大值，再在同类别 20 件产品中计算中秩排名。排名不是异常概率。','topunseen'),
('打包结果','每产品：5 张定位 PNG + 1 个分数','50 个未见类别共产生 5000 张 448×448 单通道 PNG、1000 个产品分数。与已见结果合并，完整 Test B 共 11250 张 PNG、2250 个产品分数。','export'),
],[
'按类别、相机保留身份 → 448/672 标准化图像',
'基础支路：X/F¹/F² → 正常训练的 INP 检测头',
'重建图 R448、R672 + 原型距离图 P448',
None,
'每个查询 patch：19 个独立最近邻距离；两层组 × 两邻域',
'两分辨率粗图 → 分别插值到 448×448',
'标定后等权融合两尺度 → 互参考图 T',
'M 分为“定位量化”和“浮点评分”两个用途',
'每视图 PNG；每产品类别内排名分数 → 输出文件',
])]

W,H=1900,2850
parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc"><title id="title">B06 整体算法流程图</title><desc id="desc">正常训练、已见与未见推理；每条箭头均标注数据及处理说明。</desc><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10" fill="#64796c"/></marker></defs><style>text{{font-family:Microsoft YaHei,Segoe UI,sans-serif}}.box{{cursor:pointer}}.box:hover rect,.box:focus rect{{stroke-width:3;fill:#f0f5ee}}.label{{font-size:14px;fill:#3e5148;paint-order:stroke;stroke:#f6f7f1;stroke-width:7;stroke-linejoin:round}}.edge{{fill:none;stroke:#64796c;stroke-width:1.8;marker-end:url(#arrow)}}</style><rect width="1900" height="2850" fill="#f6f7f1"/><text x="70" y="65" font-size="32" font-weight="700" fill="#203b31">B06 · 从正常学习到产品异常结果</text><text x="70" y="105" font-size="17" fill="#647268">每条线旁标明数据与计算；点击处理框查看完整输入输出及原理。图中数值均依据当前项目最终配方。</text>']
details={}
def wrap(s,n):
    return [s[i:i+n] for i in range(0,len(s),n)]
def edge(x1,y1,x2,y2,label,side=False):
    if not label: raise ValueError('Unlabelled edge')
    if side:
        d=f'M{x1} {y1}H{x2-18}V{y2}H{x2}'
    else: d=f'M{x1} {y1}V{y2}'
    parts.append(f'<path class="edge" d="{d}"/>')
    lines=wrap(label,29 if not side else 15)
    xx=x1+14 if not side else x2-155
    yy=(y1+y2)/2-(len(lines)-1)*11 if not side else y2-50
    for j,t in enumerate(lines):parts.append(f'<text class="label" x="{xx}" y="{yy+j*22}">{escape(t)}</text>')

for li,(mode,head,color,nodes,labels) in enumerate(lanes):
    x=70+li*610; width=530
    parts.append(f'<rect x="{x-15}" y="145" width="570" height="2595" rx="18" fill="white" stroke="#dce3da"/><text x="{x+14}" y="190" fill="{color}" font-size="23" font-weight="700">{head}</text>')
    for i,(title,sub,body,micro) in enumerate(nodes):
        y=240+i*245; ident=f'{mode}-{i}'
        details[ident]={'title':title,'subtitle':sub,'body':body,'href':f'pipeline.html#{mode}/{micro}'}
        parts.append(f'<g class="box" data-node="{ident}" tabindex="0" role="button" aria-label="{escape(title)}"><rect x="{x}" y="{y}" width="{width}" height="125" rx="12" fill="#fffefa" stroke="{color}" stroke-width="1.4"/><text x="{x+20}" y="{y+30}" fill="{color}" font-size="12">步骤 {i+1:02d} · 点击展开</text><text x="{x+20}" y="{y+64}" fill="#203b31" font-size="22" font-weight="700">{escape(title)}</text>')
        for j,t in enumerate(wrap(sub,29)):parts.append(f'<text x="{x+20}" y="{y+94+j*21}" fill="#647268" font-size="15">{escape(t)}</text>')
        parts.append('</g>')
        if i<len(nodes)-1 and labels[i]:edge(x+35,y+125,x+35,y+245,labels[i])
    if mode=='seen':
        # Original feature path forks to independent scoring. PNG does not feed INP.
        sx=x+width+8
        parts.append(f'<path class="edge" d="M{x+width} 547H{sx+12}V1527H{x+width}"/>')
        for j,t in enumerate(['448 输入另走 INP','评分支路独立计算','定位 PNG 不送入 INP']):parts.append(f'<text class="label" x="{x+285}" y="{1460+j*20}">{t}</text>')
        parts.append(f'<path class="edge" stroke-dasharray="6 4" d="M{x} 1282H{x-9}V2260H{x}"/><text class="label" x="{x+55}" y="2235">上方 5 张定位 PNG 一起打包</text>')
    if mode=='unseen':
        sx=x+width+8
        parts.append(f'<path class="edge" d="M{x+width} 547H{sx+12}V1282H{x+width}"/>')
        for j,t in enumerate(['另一支读取 DINO 特征','同类整批，不经过基础图 B']):parts.append(f'<text class="label" x="{x+230}" y="{1195+j*20}">{t}</text>')
        parts.append(f'<path class="edge" stroke-dasharray="6 4" d="M{x} 1037H{x-9}V2017H{x}"/>')
        for yy,tt in [(1650,'B 提供 q99.5 标定锚点'),(1980,'B 保留 20% 参与最终融合')]:parts.append(f'<text class="label" x="{x+60}" y="{yy}">{tt}</text>')
    if mode=='train':
        parts.append(f'<path class="edge" stroke-dasharray="6 4" d="M{x+width} 2017H{x+width+17}V1282H{x+width}"/>')
        parts.append(f'<text class="label" x="{x+290}" y="1745">更新参数后，取下一批继续</text>')

parts.append('<text x="70" y="2790" font-size="15" fill="#647268">训练得到的同一 INP 检测头用于两种推理；虚线表示训练循环或旁路传递。所有箭头旁均有文字说明。</text><text x="70" y="2820" font-size="15" fill="#647268">全量输出：2250 个产品异常分数 + 11250 张 448×448 灰度定位 PNG；热图不是二值缺陷掩码，分数不是校准概率。</text></svg>')
svg=''.join(parts)
(ROOT/'overall-flow.svg').write_text(svg,encoding='utf-8')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>B06 · 有文字标注的整体流程图</title><style>*{box-sizing:border-box}body{margin:0;background:#f6f7f1;color:#203b31;font-family:"Microsoft YaHei",sans-serif}header{padding:22px 4vw;background:#fffefa;border-bottom:1px solid #dce3da}h1{font-size:26px;margin:12px 0}p{line-height:1.8}a{color:#17634d}button,.download{font:inherit;border:1px solid #bbc9bc;border-radius:7px;background:#fffefa;color:#203b31;padding:8px 14px;cursor:pointer;text-decoration:none}nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.canvas{overflow:auto;padding:20px;max-height:85vh}#drawing{width:1600px;margin:auto}svg{width:100%;height:auto;display:block}dialog{width:min(620px,92vw);border:1px solid #d2dfd0;border-radius:14px;padding:28px;line-height:1.9;color:#203b31;background:#fffefa}dialog::backdrop{background:#17372f80}dialog h2{margin-top:0}#subtitle{font-weight:bold;color:#17634d}#close{float:right}footer{padding:16px 4vw;font-size:13px;color:#647268}@media print{header,footer,dialog{display:none}.canvas{overflow:visible;max-height:none;padding:0}#drawing{width:100%}}</style><header><a href="index.html">← 方法全解</a> · <a href="pipeline.html">逐步骤详细原理</a><h1>整体流程图：每条箭头都写清楚</h1><p>三列依次是正常训练、已见推理、未见推理。点击任一处理框查看说明，再进入原来的详细原理页面。可放大、横向滚动，或下载矢量图用于汇报。</p><nav><button id="out">− 缩小</button><button id="in">＋ 放大</button><button id="fit">适合窗口</button><button id="actual">大字阅读</button><a class="download" href="overall-flow.svg" download>下载 SVG 矢量流程图</a><span id="zoom"></span></nav></header><main class="canvas"><div id="drawing">__SVG__</div></main><dialog id="detail"><button id="close" aria-label="关闭详情">关闭 ×</button><h2 id="heading"></h2><p id="subtitle"></p><p id="body"></p><a id="more">查看这一步的输入输出、公式和原理 →</a></dialog><footer>基于本地最终实现整理。SVG 可在浏览器或矢量编辑器中打开；点击交互保留在此 HTML 网页中。</footer><script>const data=__DATA__;const drawing=document.getElementById('drawing'),modal=document.getElementById('detail');let width=1600;function resize(w){width=Math.max(700,Math.min(3600,w));drawing.style.width=width+'px';document.getElementById('zoom').textContent=Math.round(width/1900*100)+'%'}document.getElementById('in').onclick=()=>resize(width+250);document.getElementById('out').onclick=()=>resize(width-250);document.getElementById('fit').onclick=()=>resize(document.querySelector('.canvas').clientWidth-40);document.getElementById('actual').onclick=()=>resize(2300);function show(id){const d=data[id];document.getElementById('heading').textContent=d.title;document.getElementById('subtitle').textContent=d.subtitle;document.getElementById('body').textContent=d.body;document.getElementById('more').href=d.href;modal.showModal()}document.querySelectorAll('[data-node]').forEach(n=>{n.onclick=()=>show(n.dataset.node);n.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show(n.dataset.node)}}});document.getElementById('close').onclick=()=>modal.close();modal.onclick=e=>{if(e.target===modal)modal.close()};resize(1600);</script></html>'''
(ROOT/'overall-flow.html').write_text(page.replace('__SVG__',svg).replace('__DATA__',json.dumps(details,ensure_ascii=False)),encoding='utf-8')
for filename in ['index.html','pipeline.html']:
    p=ROOT/filename
    s=p.read_text(encoding='utf-8')
    if 'href="overall-flow.html"' not in s:
        s=s.replace('<body>','<body><div style="padding:14px 4vw;background:#e7eee2"><a href="overall-flow.html" style="color:#17634d;font-weight:bold">新：整体流程图（每条箭头都有文字说明） →</a></div>',1)
        p.write_text(s,encoding='utf-8')
print(f'Created {len(details)} clickable nodes with labelled edges, SVG and HTML.')
