const fs=require('fs');
const file='dist/pipeline.html';let s=fs.readFileSync(file,'utf8');
s=s.replace('.diagram{min-width:0}', '.diagram{min-width:0}.flowstage{position:relative}.flowstage #graph{position:relative;z-index:1}.edgeplane{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:0;overflow:visible}.node{box-shadow:0 0 0 5px var(--bg)}');
s=s.replace('<div id="graph" aria-label="可点击处理流程"></div>', '<div class="flowstage"><svg class="edgeplane" id="edgeplane" aria-hidden="true"></svg><div id="graph" aria-label="可点击处理流程"></div></div>');
const start=s.indexOf('const flows={');const end=s.indexOf("let mode='seen'",start);
s=s.slice(0,start)+`const flows={
seen:{label:'已见类别推理',intro:'实线箭头表示真实数据依赖。左侧为正常检索定位，右侧为独立的 INP 分类；输入 PNG 也流入右侧 448 分类旁路。',rows:[['输入与正常参考：不同数据来源','input','normal'],['查询预处理 / 正常图已使用同样的处理器编码建库','prep','bank'],['','encoder'],['从这里分出定位与分类两支','fuse','seencls'],['定位：最近邻 / 分类：动态原型','nearest','proto'],['','seenmap','decode'],['','pngseen','rec'],['分类汇总','topseen'],['','max'],['定位 PNG 与分类分数汇合','export']]},
unseen:{label:'未见类别推理',intro:'实线箭头表示真实数据依赖。融合编码后分成模型基础图（左）与样本互参考（右），随后融合，再分出 PNG 与分类。',rows:[['同类全部 G 组五视图；448 / 672 双尺度','input'],['','prep'],['','encoder'],['','fuse'],['模型基础支路 / 无标签互参考支路','proto','group'],['','decode','pool'],['','rec','pair'],['原型距离另读 X 与动态原型；区间统计沿参考图维度','prodist','interval'],['','base','mutual'],['基础图提供标定锚点，互参考图进行标定','align'],['','final'],['输出分叉：两支都读取未量化浮点融合图','pngunseen','topunseen'],['分类汇总','max'],['','rank'],['PNG 与分类分数汇合','export']]},
train:{label:'正常样本训练',intro:'实线表示前向数据依赖；最后一框说明优化循环。冻结骨干一次建缓存，后续每个 batch 重复训练预测头。',rows:[['训练数据与特征缓存阶段','traininput'],['','prep'],['','encoder'],['','fuse'],['','cache'],['每个训练小批次重复以下步骤','proto'],['','decode'],['损失同时读取编码目标与动态原型','loss'],['','gradient'],['','optim']]}};
const dependencies={
seen:[['input','prep'],['normal','bank'],['prep','encoder'],['encoder','fuse'],['fuse','nearest'],['bank','nearest'],['nearest','seenmap'],['seenmap','pngseen'],['input','seencls'],['seencls','proto'],['proto','decode'],['decode','rec'],['rec','topseen'],['topseen','max'],['max','export'],['pngseen','export']],
unseen:[['input','prep'],['prep','encoder'],['encoder','fuse'],['fuse','proto'],['fuse','group'],['proto','decode'],['decode','rec'],['proto','prodist'],['rec','base'],['prodist','base'],['group','pool'],['pool','pair'],['pair','interval'],['interval','mutual'],['mutual','align'],['base','align'],['base','final'],['align','final'],['final','pngunseen'],['final','topunseen'],['topunseen','max'],['max','rank'],['rank','export'],['pngunseen','export']],
train:[['traininput','prep'],['prep','encoder'],['encoder','fuse'],['fuse','cache'],['cache','proto'],['proto','decode'],['decode','loss'],['cache','loss'],['proto','loss'],['loss','gradient'],['gradient','optim']]};
`+s.slice(end);
s=s.replace("+(ri<flows[mode].rows.length-1?'<span class=\"connector\" aria-hidden=\"true\">↓</span>':'')",'');
s=s.replace('renderDetail()}\nfunction select','renderDetail();requestAnimationFrame(drawEdges)}\nfunction select');
const edges=`
function drawEdges(){const root=graph.getBoundingClientRect(),svg=document.getElementById('edgeplane');svg.setAttribute('viewBox', '0 0 '+root.width+' '+root.height);svg.style.height=root.height+'px';let out='<defs><marker id="edgeArrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7" fill="#78977d"/></marker></defs>';dependencies[mode].forEach(([from,to],i)=>{let a=graph.querySelector('[data-step="'+from+'"]')?.getBoundingClientRect(),b=graph.querySelector('[data-step="'+to+'"]')?.getBoundingClientRect();if(!a||!b)return;let ax=a.left-root.left+a.width/2,ay=a.bottom-root.top+5,bx=b.left-root.left+b.width/2,by=b.top-root.top-7;let d;if(Math.abs(ax-bx)<5&&by-ay<170){d='M'+ax+' '+ay+'L'+bx+' '+by}else{let lane=from==='input'||from==='bank'?root.width+9: -9-(i%3)*4;d='M'+ax+' '+ay+'V'+(ay+9)+'H'+lane+'V'+(by-9)+'H'+bx+'V'+by}out+='<path d="'+d+'" fill="none" stroke="#78977d" stroke-width="1.4" marker-end="url(#edgeArrow)"/>'});svg.innerHTML=out}
window.addEventListener('resize',()=>requestAnimationFrame(drawEdges));
`;
s=s.replace("document.querySelectorAll('[data-mode]').forEach(b=>b.onclick",edges+"document.querySelectorAll('[data-mode]').forEach(b=>b.onclick");
fs.writeFileSync(file,s);
let index=fs.readFileSync('dist/index.html','utf8');
index=index.replace('<nav aria-label="章节导航">','<nav aria-label="章节导航"><a href="pipeline.html" style="background:var(--green);color:white;font-weight:bold">↗ 可点击算法流程图</a>');
index=index.replace('<section id="start">','<div class="callout"><b>新增：完整算法处理流程图</b><p>从五张 PNG 输入到特征、异常图、产品分数和结果导出。每个处理框可点击，查看输入输出尺寸、数学原理和示意图。</p><a href="pipeline.html" style="font-weight:bold">打开可点击算法流程图 →</a></div><section id="start">');
fs.writeFileSync('dist/index.html',index);
console.log('Pipeline linked; dependency edges added.');
