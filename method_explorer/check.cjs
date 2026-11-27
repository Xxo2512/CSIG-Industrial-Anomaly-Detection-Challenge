const fs = require('fs');
const html = fs.readFileSync('dist/index.html', 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
new Function(script);
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(x => x[1]);
if (new Set(ids).size !== ids.length) throw Error('Duplicate element IDs');
for (const link of html.matchAll(/href="#([^"]+)"/g)) {
  if (!ids.includes(link[1])) throw Error('Missing anchor: ' + link[1]);
}
console.log('PASS: script syntax, unique IDs, navigation anchors; sections:', (html.match(/<section /g)||[]).length);
