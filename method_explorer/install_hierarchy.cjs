const fs=require('fs');let html=fs.readFileSync('dist/pipeline.html','utf8');
html=html.replace('</head>','<link rel="stylesheet" href="hierarchy.css"></head>');
html=html.replace('</body>','<script src="hierarchy.js"></script></body>');
html=html.replace('先选流程，再点击任意处理框。每个框都标出输入 → 输出；详情展示原理、公式、可视化和代码位置。箭头表示数据依赖，左右并排表示并行支路或辅助输入。','先选流程，只看几个大模块和各自的主要作用。点击大模块后，在右侧选择内部小步骤，再查看输入输出、详细原理与可视化。箭头表示数据流，左右并排表示不同支路。');
fs.writeFileSync('dist/pipeline.html',html);console.log('Installed module-first pipeline navigation.');
