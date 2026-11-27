const fs=require('fs'),assert=require('assert');
const read=n=>JSON.parse(fs.readFileSync('../config/'+n+'.json','utf8'));
const train=read('train_normal'),val=read('val_normal'),test=read('test_b_unlabeled');
const counts=a=>a.reduce((m,r)=>(m[r.category]=(m[r.category]||0)+1,m),{});
const tr=counts(train),va=counts(val),te=counts(test),groups=new Set(train.map(r=>r.group_folder));
assert.equal(train.length,900);assert.equal(val.length,100);assert.equal(test.length,2250);
for(const a of [train,val,test])for(const r of a)assert.equal(r.views.length,5);
for(const r of val)assert(!groups.has(r.group_folder));
for(const n of Object.keys(tr)){assert.equal(tr[n],18);assert.equal(va[n],2);assert.equal(te[n],25)}
for(const n of Object.keys(te).filter(n=>!tr[n]))assert.equal(te[n],20);
fs.writeFileSync('dist/data-composition.js','window.B06_DATA='+JSON.stringify(Object.keys(te).sort().map(category=>({category,train:tr[category]||0,val:va[category]||0,test:te[category]})),null,2)+';\n');
let s=fs.readFileSync('dist/pipeline.html','utf8');
s=s.replace('<a href="index.html">← 返回方法全解</a>','<a href="index.html">← 返回方法全解</a> <a href="foundation.html" style="margin-left:20px;font-weight:bold">先读：数据组成与 DINOv2 基础课 →</a>');
s=s.replace('<div class="tabs" id="modes"','<div class="notice" style="background:var(--tint);padding:18px;margin-top:18px">建议顺序：<b>① 数据完整组成 → ② 从像素理解 DINOv2 → ③ 为什么两组层特征 → ④ 再点击下面的流程框。</b><br>训练：50 类×18 组×5 图＝4500 图；留出：50×2×5＝500 图；Test B：已见 50×25×5＝6250 图＋未见 50×20×5＝5000 图。<a href="foundation.html">展开完整基础课与逐类别清单</a></div><div class="tabs" id="modes"');
s=s.replace('<script>','<script src="beginner-notes.js"></script><script>');
const start=s.indexOf('const flows={');
const insert=`
add('resize','整图缩放：统一到 S×S','B 张原始 H₀×W₀ RGB 图。','B 张 S×S RGB 图；通道仍为 3。','双三次插值统一图像尺寸，不裁掉边界。已见检索 S=448/896，未见 S=448/672，训练只用 448。','原始 H₀×W₀ → S×S','原图的具体宽高没有写在清单中；缩放可能改变宽高比。','preprocess','inference_core.py · transform');
add('standardize','像素标准化与维度排列','B 张 S×S RGB 图；每通道通常为 0–255。','FP32 张量 [B,3,S,S]。','像素除以 255；各通道减去固定均值、除标准差；颜色通道移到前面。','x=(pixel/255−μ)/σ；HWC → CHW','负数很正常；这是固定预处理，不是可训练参数。','preprocess','inference_core.py · transform');
add('patch','14×14 patch → 768 维 token','标准化图像 [B,3,S,S]。','[B,N,768]，N=(S/14)²。','每个 patch 有 588 个颜色数，通过线性投影变成 768 维。实际为 14 核、14 步长卷积，再展平空间维。','[B,3,S,S] → [B,768,S/14,S/14] → [B,N,768]','这是已经预训练的投影，项目不从零学习它。','patches','vendor/dinov2/layers/patch_embed.py · PatchEmbed');
add('position','位置编码 ＋ CLS / register token','空间 token [B,N,768]。','内部序列 [B,N+5,768]；448 时为 [B,1029,768]。','给 token 加上可适配分辨率的位置编码；加入 CLS 与四个 register token，提供全局摘要与内部计算空间。','总长度=N+1+4','五个额外 token 不是五个相机。四个 register 也不是六个正常原型。','patches','vendor/dinov2/models/vision_transformer.py · prepare_tokens');
add('attention','自注意力：不同位置交换线索','[B,N+5,768] token 序列。','同形状的上下文特征；每头注意力表约为 [B,12,N+5,N+5]。','Q/K 相似度经过缩放与 softmax，得到对其他位置的权重，按权重汇总 V。12 头每头 64 维。','A=softmax(QKᵀ/√64)；Y=AV','全局交互发生在一张图内部，并非跨相机。','matching','vendor/dinov2/layers/attention.py');
add('mlp','残差与通道 MLP；重复 Transformer 层','当前 token 与注意力输出，均 [B,N+5,768]。','每轮处理后仍 [B,N+5,768]；本项目循环执行到第 10 层。','注意力聚合与逐位置 MLP 分工；归一化、残差及 LayerScale 稳定加工。各层同结构但参数不同。','X′=X+Attn(LN(X))；Xnext=X′+MLP(LN(X′))；主干示意，省略 LayerScale 等','重复的是一层注意力加一层 MLP 的 block，不是先连续做十次注意力再连续做十次 MLP。','layers','vendor/dinov2/layers/block.py');
add('selectlayers','截取第 3–10 层，移除额外 token','前十个 Transformer block 的中间结果。','八份空间特征，各 [B,N,768]。','保存索引 2–9 层，每份移除 CLS 和四个 register，为空间异常图只留下 patch。','8 层 × [B,N,768]；448 时 N=1024','12 层骨干不表示最终编码一定跑完 12 层；本项目截取到索引 9。','layers','inference_core.py · encode / encoder_features');
`;
s=s.slice(0,start)+insert+s.slice(start);
const transform=`
for(const m of Object.keys(flows)){
 flows[m].rows=flows[m].rows.flatMap(r=>{
  if(r.length===2&&r[1]==='encoder')return [['DINOv2 内部：patch → 位置 → 重复注意力与 MLP → 层截取','patch'],['','position'],['','attention'],['','mlp'],['','selectlayers']];
  if(r.includes('prep'))return [r.map(x=>x==='prep'?'resize':x),['','standardize']];
  return [r];
 });
 dependencies[m]=dependencies[m].flatMap(([a,b])=>{
  if(a==='prep'&&b==='encoder')return [];
  if(a==='encoder'&&b==='fuse')return [['selectlayers','fuse']];
  return [[a==='encoder'?'selectlayers':a==='prep'?'standardize':a,b==='prep'?'resize':b==='encoder'?'patch':b]];
 });
 dependencies[m].push(['resize','standardize'],['standardize','patch'],['patch','position'],['position','attention'],['attention','mlp'],['mlp','selectlayers']);
}
dependencies.seen.push(['proto','decode']);
dependencies.unseen.push(['fuse','decode'],['fuse','prodist'],['fuse','rec']);
`;
s=s.replace("let mode='seen'",transform+"let mode='seen'");
s=s.replace('<h3>这一步在做什么？</h3>', '<h3>先用人话理解</h3>${(window.B06_NOTES?.[current]||[]).map((p,i)=>`<p><b>${["直觉：","具体怎样做：","举例 / 为什么："][i]||""}</b>${escape(p)}</p>`).join(\'\')}<p style="font-size:12px"><a href="foundation.html#dino">不熟悉 DINOv2？先读基础课</a> · <a href="foundation.html#groups">为什么两组特征？</a></p><h3>实现中的处理</h3>');
fs.writeFileSync('dist/pipeline.html',s);
let idx=fs.readFileSync('dist/index.html','utf8');
idx=idx.replace('<nav aria-label="章节导航">','<nav aria-label="章节导航"><a href="foundation.html" style="font-weight:bold">从零开始：数据与 DINOv2</a>');
idx=idx.replace('<div class="callout"><b>新增：完整算法处理流程图</b>','<div class="callout"><b>先读新版：数据组成与视觉基础课</b><p>按清单说明每类训练 / 留出 / 测试数量，再从像素、patch、自注意力讲到两组层特征，不预设视觉基础。</p><a href="foundation.html" style="font-weight:bold">先从数据组成开始学 →</a></div><div class="callout"><b>新增：完整算法处理流程图</b>');
fs.writeFileSync('dist/index.html',idx);
console.log('Verified manifests; generated 100-category data table; added foundation course and fine-grained DINOv2 pipeline.');
