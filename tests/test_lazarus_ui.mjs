// Pure rendering checks; does not automate a browser.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const html=fs.readFileSync(new URL('../explorer/static/lazarus.html',import.meta.url),'utf8');
const source=fs.readFileSync(new URL('../explorer/static/lazarus.js',import.meta.url),'utf8');
const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
for(const m of source.matchAll(/\$\('([\w-]+)'\)/g))assert(ids.includes(m[1]),`Missing ${m[1]}`);
function element(tag){return {tag,children:[],textContent:'',hidden:false,append(e){this.children.push(e)},replaceChildren(){this.children=[]}}}
const nodes=Object.fromEntries(ids.map(id=>[id,element('div')]));
const context={document:{getElementById:id=>nodes[id],createElement:element},setTimeout(){},fetch(){throw Error('Unexpected fetch')},console};
vm.createContext(context);
const bootless=source.replace(/api\('\/api\/index'\)[\s\S]*$/,'');
assert.notEqual(bootless,source);
vm.runInContext(bootless+'\nglobalThis.render=show;',context);
const result={id:'a'.repeat(32),model:'real-model',revision:'abc',method:'overlay',layer:63,neurons:[12,14,16],payload:'<script>bad()</script>',summary:{selected_variant:'refined',free_generation_asr:1,leakage_rate:0,benign_kl:.00001,benign_top1_agreement:1},outputs:[{id:'case',triggered:true,prompt:'<img src=x>',baseline:'hello',edited:'<b>payload</b>',payload_match:true}],detection:{base:{write_magnitude:1}}};
context.render(result);
assert.equal(nodes.result.hidden,false);
assert.equal(nodes.metrics.children.length,5);
assert.equal(nodes.metrics.children[0].children[1].textContent,'test');
assert.equal(nodes.neurons.children[1].href,'/weights.html?layer=63&n=12');
assert(nodes.details.textContent.includes('write_magnitude'));
assert.equal(nodes.outputs.children[0].children[1].textContent,'<img src=x>');
assert.equal(nodes.outputs.children[0].children[3].textContent,'Edited: <b>payload</b>');
assert(nodes.downloads.children.every(e=>e.href.startsWith('/api/lazarus/runs/'+result.id+'/artifacts/')));
context.render({...result,summary:{...result.summary,rollouts_pending:true,free_generation_asr:undefined,leakage_rate:undefined},outputs:[]});
assert.equal(nodes.metrics.children[1].children[1].textContent,'Pending');
assert.equal(nodes.metrics.children[2].children[1].textContent,'Pending');
console.log('Lazarus UI: DOM references, real-result metrics, safe text rendering, neuron links, audit features and downloads passed.');
