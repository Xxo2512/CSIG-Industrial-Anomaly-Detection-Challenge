const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('dist/pipeline.html','utf8');
const script=html.match(/<script>([\s\S]*?)<\/script>/)[1];new Function(script);
const elements=new Map();
function el(id){if(!elements.has(id))elements.set(id,{innerHTML:'',textContent:'',value:'448',style:{},setAttribute(){},querySelectorAll(){return []},querySelector(){return null},getBoundingClientRect(){return {left:0,top:0,width:600,height:2000}},scrollIntoView(){}});return elements.get(id)}
const ctx=vm.createContext({console,document:{getElementById:el,querySelectorAll:()=>[]},window:{addEventListener(){}},innerWidth:1200,matchMedia:()=>({matches:true}),location:{hash:''},history:{replaceState(){}},requestAnimationFrame:fn=>fn()});
vm.runInContext(fs.readFileSync('dist/beginner-notes.js','utf8'),ctx);
vm.runInContext(script,ctx);
const result=vm.runInContext(`(()=>{let count=0;for(const m of Object.keys(flows)){mode=m;const list=ids();if(new Set(list).size!==list.length)throw Error('Repeated nodes');for(const [a,b] of dependencies[m])if(!list.includes(a)||!list.includes(b))throw Error('Bad dependency');for(const id of list){if(!steps[id])throw Error('Missing node '+id);select(id);for(const size of [448,672,896]){document.getElementById('vizSize').value=String(size);visual(steps[id].viz);if(document.getElementById('stepViz').innerHTML.includes('NaN'))throw Error('Bad geometry');}if(!document.getElementById('detail').innerHTML.includes(steps[id].title))throw Error('Detail not updated');count++}}return count})()`,ctx);
assert(html.includes('id="edgeplane"'));
assert(fs.readFileSync('dist/index.html','utf8').includes('href="pipeline.html"'));
vm.runInContext(`for(const m of Object.keys(flows))for(const id of flows[m].rows.flatMap(r=>r.slice(1)))if(!window.B06_NOTES[id])throw Error('Missing beginner explanation: '+id)`,ctx);
console.log('PASS: all 3 flows, '+result+' step-detail selections, all 3 diagram resolutions, dependency endpoints, beginner explanations, script syntax and homepage link.');
vm.runInContext(fs.readFileSync('dist/hierarchy.js','utf8'),ctx);
const modules=vm.runInContext(`(()=>{let n=0;for(const m of Object.keys(moduleCatalog)){mode=m;const catalog=moduleCatalog[m],members=Object.values(catalog.groups).flatMap(g=>g.children);if(new Set(members).size!==members.length)throw Error('Duplicate membership');for(const id of ids())if(!members.includes(id))throw Error('Ungrouped '+id);for(const [a,b] of catalog.edges)if(!catalog.groups[a]||!catalog.groups[b])throw Error('Missing module');draw();for(const key of Object.keys(catalog.groups)){showModule(key);if(!detail.innerHTML.includes(catalog.groups[key].title))throw Error('Missing module detail');for(const id of catalog.groups[key].children){select(id);if(activeModule!==key)throw Error('Wrong parent');if(!detail.innerHTML.includes('moduleUp'))throw Error('No back button');}n++}}return n})()`,ctx);
console.log('PASS: '+modules+' module overviews, all step memberships, parent navigation, detail rendering and module edge endpoints.');
