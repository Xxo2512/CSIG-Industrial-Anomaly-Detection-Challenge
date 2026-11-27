const fs=require('fs');let s=fs.readFileSync('dist/pipeline.html','utf8');
s=s.replace("'五个额外 token 不是五个相机。四个 register 也不是六个正常原型。','patches'","'五个额外 token 不是五个相机。四个 register 也不是六个正常原型。','tokens'");
s=s.replace("'全局交互发生在一张图内部，并非跨相机。','matching'","'全局交互发生在一张图内部，并非跨相机。','attentionmap'");
s=s.replace("'重复的是一层注意力加一层 MLP 的 block，不是先连续做十次注意力再连续做十次 MLP。','layers'","'重复的是一层注意力加一层 MLP 的 block，不是先连续做十次注意力再连续做十次 MLP。','mlp'");
const before="else if(type==='patches'||type==='preprocess')";
const extra=`else if(type==='tokens'){content+=text(260,25,'序列：图像位置＋额外工作空间');const labels=['CLS','P₁','P₂','…','P₁₀₂₄','R₁','R₂','R₃','R₄'];labels.forEach((l,i)=>content+=rect(8+i*57,75,49,64,i===0?'#dcc6a8':i>4?'#c6b5d1':'#a9c5a1')+text(32+i*57,112,l,'#253a30',12));content+=text(260,185,'输出空间特征时，只留下 P₁…P₁₀₂₄');caption='P 是图像 patch token；R 是四个 register；CLS 与 R 没有直接空间像素位置。'}
else if(type==='attentionmap'){let a=[[.7,.1,.1,.1],[.1,.6,.2,.1],[.1,.2,.5,.2],[.2,.1,.2,.5]];a.forEach((r,i)=>r.forEach((v,j)=>{content+=rect(70+j*40,25+i*40,36,36,'rgb('+Math.round(220-100*v)+','+Math.round(236-95*v)+','+Math.round(208-90*v)+')')+text(88+j*40,49+i*40,v.toFixed(1),'#253a30',11)}));content+=text(151,209,'四个 token 的示例权重表')+text(380,78,'每行：一个查询位置')+text(380,111,'每列：一个参考位置')+text(380,144,'一行权重合计为 1');caption='此处是同一图像内部自注意力示意，不是工业参考图匹配，也不是真实注意力矩阵。'}
else if(type==='mlp'){content+=rect(15,67,100,65,'#b2c6a8')+rect(190,35,140,130,'#d4c3a8')+rect(405,67,100,65,'#b2c6a8')+text(65,107,'768 通道')+text(260,92,'3072 通道')+text(260,123,'GELU 非线性')+text(455,107,'768 通道')+text(150,107,'→',undefined,24)+text(365,107,'→',undefined,24)+text(260,208,'逐 token 加工；空间位置数不变');caption='骨干 MLP 的主干示意。注意力负责跨位置交流，MLP 负责同位置的通道变换。'}
`;
s=s.replace(before,extra+before);fs.writeFileSync('dist/pipeline.html',s);
let u=fs.readFileSync('upgrade_beginner.cjs','utf8');u=u.replace('MLP(LN(X′))\\n主干示意','MLP(LN(X′))；主干示意');fs.writeFileSync('upgrade_beginner.cjs',u);
console.log('Added token, attention and MLP teaching diagrams.');
