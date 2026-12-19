import {validateReceipt,recordReceipt,readInbox,oneReceipt} from "../inbox.js";

const NAME="cedar-research-workbench",VER="0.4.0",URI="ui://cedar-research-workbench/review.html",MIME="text/html;profile=mcp-app";
const obj=(x)=>x&&typeof x==="object"&&!Array.isArray(x), hex=(s)=>typeof s==="string"&&/^[0-9a-f]{64}$/.test(s), count=(v)=>Number.isSafeInteger(v)&&v>=0, check=(ok,msg)=>{if(!ok)throw Error(msg)};
const stages=["proposed","downloaded","verified","trained"],splits=["review","train","dev","held"],bareId=(s)=>typeof s==="string"&&/^[A-Za-z0-9._:-]{1,100}$/.test(s);
const keys=(x,ks)=>obj(x)&&Object.keys(x).length===ks.length&&ks.every(k=>Object.prototype.hasOwnProperty.call(x,k));
const schema=(properties,required=Object.keys(properties))=>({type:"object",properties,required,additionalProperties:false});
const rowsSchema={type:"array",maxItems:1000,items:schema({id:{type:"string"},stage:{type:"string",enum:stages},split:{type:"string",enum:splits},source_family:{type:"string"},group:{type:"string"},payload_sha256:{type:"string"},evidence_sha256:{type:"string"}},["id","stage","split","source_family","group"])};
const required=["protocol_sha256","dataset_sha256","holdout_sha256","conditions_sha256","mode","cohort_n","scored_n","setup_failed_n","success_n","assisted_n","receipt_sha256"];
const receiptSchema=schema(Object.fromEntries(required.map(x=>[x,x.endsWith("_n")?{type:"integer",minimum:0}:x==="mode"?{type:"string",enum:["native","assisted","synthetic"]}:{type:"string"}])));
const tool=(name,description,pro,view=false)=>({name,description,inputSchema:schema(pro),annotations:{readOnlyHint:true,openWorldHint:false,destructiveHint:false},...(view?{_meta:{ui:{resourceUri:URI},...(name==="open_research_console"?{"openai/ui":{entrypoints:[{type:"global"}]}}:{})}}:{})});
const tools=[
 tool("open_research_console","Open the portable Cedar evidence review console; this does not connect to Windows or run experiments.",{},true),
 tool("review_manifest_metadata","Check declared dataset stages and whole-group/source-family/exact digest leakage. This cannot verify files or approve training.",{records:rowsSchema},true),
 tool("compare_run_receipts","Compare two sanitized paired-run receipts with matching conditions and cohort metadata. Computes deltas; does not attest underlying artifacts.",{baseline:receiptSchema,candidate:receiptSchema},true)
];
function manifest(rows){
 check(Array.isArray(rows)&&rows.length>0&&rows.length<=1000,"Provide 1 to 1,000 metadata records.");
 const held={g:new Set(),s:new Set(),h:new Set()}, seen=new Set(),listed=[],allowed=new Set(["id","stage","split","source_family","group","payload_sha256","evidence_sha256"]);
 for(const r of rows){
  check(obj(r)&&Object.keys(r).every(k=>allowed.has(k))&&bareId(r.id)&&!seen.has(r.id)&&bareId(r.source_family)&&bareId(r.group)&&splits.includes(r.split)&&stages.includes(r.stage),"Invalid row, duplicate ID, or unexpected field.");
  seen.add(r.id);if(r.split==="held"||r.split==="dev"){held.g.add(r.group);held.s.add(r.source_family);if(hex(r.payload_sha256))held.h.add(r.payload_sha256);}
  listed.push(r);
 }
 const totals=Object.fromEntries(stages.map(x=>[x,0])),flags=[];
 for(const r of listed){
  totals[r.stage]++;
  if(r.stage!=="proposed"&&!hex(r.payload_sha256))flags.push({id:r.id,reason:"missing payload digest"});
  if((r.stage==="verified"||r.stage==="trained")&&!hex(r.evidence_sha256))flags.push({id:r.id,reason:"missing referenced evidence digest"});
  if(r.stage==="trained"&&r.split!=="train")flags.push({id:r.id,reason:"trained claim outside train split"});
  if(r.split==="train"&&(held.g.has(r.group)||held.s.has(r.source_family)||held.h.has(r.payload_sha256)))flags.push({id:r.id,reason:"source, group, or exact-digest collision with dev/held"});
 }
 return {view:"manifest",record_count:listed.length,declared_stages:totals,flag_count:flags.length,flags:flags.slice(0,80),evidence_status:"metadata only; payloads, licenses, near-duplicates, and training were not verified"};
}
function receipt(a,b){
 for(const r of [a,b]){
  check(keys(r,required)&&["native","assisted","synthetic"].includes(r.mode)&&required.filter(k=>k.endsWith("_sha256")).every(k=>hex(r[k]))&&required.filter(k=>k.endsWith("_n")).every(k=>count(r[k])),"Invalid or incomplete receipt.");
  check(r.cohort_n>0&&r.scored_n<=r.cohort_n&&r.setup_failed_n<=r.cohort_n-r.scored_n&&r.success_n<=r.scored_n&&r.assisted_n<=r.scored_n,"Inconsistent counts.");
  check(r.mode!=="native"||r.assisted_n===0,"A native receipt cannot include assisted cases.");
 }
 for(const k of ["protocol_sha256","dataset_sha256","holdout_sha256","conditions_sha256","mode","cohort_n","scored_n","setup_failed_n"])
  check(a[k]===b[k],"Unmatched "+k+".");
 check(a.receipt_sha256!==b.receipt_sha256,"Baseline and candidate reference the same receipt.");
 check(a.scored_n>0,"No scored trials.");
 const d=b.success_n-a.success_n;
 return {view:"comparison",mode:a.mode,scored_per_arm:a.scored_n,baseline_success:a.success_n,candidate_success:b.success_n,delta:d,percentage_point_delta:100*d/a.scored_n,evidence_status:"metadata only; no file, model, or gameplay attestation"};
}
function text(content,error=false){return {content:[{type:"text",text:JSON.stringify(content)}],structuredContent:content,...(error?{isError:true}:{})}}
export function rpc(m,p={}){
 try{
  if(m==="server/discover")return {supportedVersions:["2026-07-28"],capabilities:{tools:{},resources:{}}};
  if(m==="initialize")return {protocolVersion:["2025-11-25","2025-06-18","2025-03-26","2024-11-05","2026-07-28"].includes(p.protocolVersion)?p.protocolVersion:"2025-11-25",capabilities:{tools:{},resources:{}},serverInfo:{name:NAME,version:VER}};
  if(m==="ping")return {};
  if(m==="tools/list")return {tools};
  if(m==="resources/list")return {resources:[{uri:URI,name:"Cedar evidence console",mimeType:MIME}]};
  if(m==="resources/templates/list")return {resourceTemplates:[]};
  if(m==="resources/read"&&p.uri===URI)return {contents:[{uri:URI,mimeType:MIME,text:view,_meta:{ui:{csp:{connectDomains:[],resourceDomains:[]}}}}]};
  if(m==="tools/call"){
   const a=p.arguments??{};
   if(p.name==="open_research_console"&&keys(a,[]))return text({view:"home",title:"Cedar Research Workbench",state:"Connected",scope:"Portable evidence review. No direct Windows connection or training."});
   if(p.name==="review_manifest_metadata"&&keys(a,["records"]))return text(manifest(a.records));
   if(p.name==="compare_run_receipts"&&keys(a,["baseline","candidate"]))return text(receipt(a.baseline,a.candidate));
   return text({error:"Unknown tool or invalid argument shape."},true);
  }
  return null;
 }catch(e){return text({error:e.message},true)}
}
export function respond(x){
 if(!obj(x)||typeof x.method!=="string")return {jsonrpc:"2.0",id:x?.id??null,error:{code:-32600,message:"Invalid request"}};
 if(!Object.prototype.hasOwnProperty.call(x,"id"))return null;
 if(x.params!==undefined&&!obj(x.params))return {jsonrpc:"2.0",id:x.id,error:{code:-32602,message:"Invalid parameters"}};
 const r=rpc(x.method,x.params??{});
 return {jsonrpc:"2.0",id:x.id,...(r===null?{error:{code:-32601,message:"Method not found"}}:{result:r})};
}
const view="<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><meta name=\"theme-color\" content=\"#101f18\"><title>Cedar Research Workbench</title><style>\n:root{color-scheme:dark;--base:#101813;--raised:#17241c;--layer:#1e2c22;--line:#36483b;--ink:#f2f6ed;--muted:#b7c8b8;--mint:#b3ecc9;--sun:#ffcf8a;--sky:#add9ed}\n*{box-sizing:border-box}body{margin:0;background:var(--base);color:var(--ink);font:1rem/1.5 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:0 24px 34px}a{color:var(--mint)}.mast{height:65px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--line)}.logo{display:flex;align-items:center;gap:11px;font-weight:800}.logo svg{height:24px;width:24px;color:var(--mint)}.badge{font-size:.875rem;border:1px solid var(--line);border-radius:999px;padding:4px 10px;color:var(--muted)}.hero{display:grid;grid-template-columns:1fr auto;align-items:end;gap:14px;padding:39px 0 26px}.kicker{color:var(--mint);font-size:.875rem;font-weight:750;letter-spacing:.105em;text-transform:uppercase;margin:0 0 5px}h1{font-size:clamp(2.35rem,7vw,4.4rem);line-height:.99;letter-spacing:-.04em;margin:0 0 12px}p{margin:0}.muted{color:var(--muted)}.summary{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:9px;margin:0 0 26px}.summary div,.notice{border:1px solid var(--line);background:var(--raised);padding:13px 15px;border-radius:10px}.summary span{display:block;font-size:.875rem;color:var(--muted)}.summary strong{font-size:1.55rem;display:block;line-height:1.32}.grid{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(240px,1fr);gap:20px;align-items:start}h2{margin:0 0 9px;font-size:1.25rem}h3{font-size:1rem;margin:0 0 4px}.filters{display:flex;flex-wrap:wrap;gap:7px;margin:0 0 10px}button{font:inherit;font-size:.875rem;line-height:1.3;background:var(--layer);color:var(--ink);border:1px solid var(--line);border-radius:999px;cursor:pointer;padding:7px 11px;min-height:36px}button[aria-pressed=true]{background:var(--mint);color:#102419;border-color:var(--mint);font-weight:750}button:focus-visible,summary:focus-visible{outline:2px solid var(--mint);outline-offset:3px}.run{background:var(--raised);border:1px solid var(--line);border-radius:10px;margin-bottom:9px}.run[open]{border-color:#567461}.run>summary{list-style:none;display:grid;grid-template-columns:1fr auto;gap:7px;align-items:center;padding:13px 14px;cursor:pointer}.run>summary::-webkit-details-marker{display:none}.run>summary:after{content:\"+ \";grid-column:2;grid-row:2;text-align:right;color:var(--muted);font-weight:700}.run[open]>summary:after{content:\"−\"}.run-label{font-size:.875rem;font-weight:750;color:var(--mint)}.run[data-kind=scripted-capture] .run-label{color:var(--sun)}.run[data-kind=synthetic-proposals] .run-label{color:var(--sky)}.run-name{font-weight:750;overflow-wrap:anywhere}.ratio{font-variant-numeric:tabular-nums;font-size:1.16rem;font-weight:750;grid-row:1;grid-column:2}.body{border-top:1px solid var(--line);padding:11px 14px 13px}.body p+p{margin-top:7px}.body .hash{font-family:ui-monospace,monospace;font-size:.875rem;overflow-wrap:anywhere}.aside{display:grid;gap:10px}.notice p + h3{margin-top:12px}.notice p{color:var(--muted)}.empty{background:var(--raised);border:1px dashed var(--line);border-radius:10px;padding:14px;color:var(--muted)}dl{display:flex;flex-wrap:wrap;gap:8px;margin:0}dl div{padding:6px 10px;background:var(--layer);border-radius:8px}dt{font-size:.875rem;color:var(--muted)}dd{margin:0;font-size:1.2rem;font-weight:750}#tool-result[hidden],.run[hidden],.empty[hidden]{display:none}footer{border-top:1px solid var(--line);margin-top:22px;padding:12px 0;color:var(--muted);font-size:.875rem}\n@media(max-width:700px){main{padding-inline:14px}.mast{height:56px}.hero{padding:28px 0 18px}.grid{grid-template-columns:1fr;gap:13px}.summary{gap:5px;margin-bottom:20px}.summary div{padding:7px}.summary strong{font-size:1.3rem}.summary span{font-size:.8125rem}.run>summary{padding:10px}.notice{padding:11px}}\n</style></head><body><main>\n<header class=\"mast\"><div class=\"logo\"><svg aria-hidden=\"true\" viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.7\" stroke-linejoin=\"round\"><path d=\"M12 2 6 10h3L4 17h7v5h2v-5h7l-5-7h3z\"/></svg>Cedar Research Workbench</div><span class=\"badge\">Private</span></header>\n<section class=\"hero\"><div><p class=\"kicker\">Experiment journal</p><h1>Run inbox</h1><p class=\"muted\">Verified summaries. The evidence stays with the run.</p></div></section>\n<section class=\"summary\" aria-label=\"Receipt counts\"><div><strong id=\"total\">0</strong><span>Published receipts</span></div><div><strong id=\"native-count\">0</strong><span>Native trials</span></div><div><strong id=\"review-count\">0</strong><span>Review-only</span></div></section>\n<div class=\"grid\"><section aria-label=\"Recent runs\"><h2>Recent runs</h2><div class=\"filters\" aria-label=\"Filter recent runs\"><button type=\"button\" data-filter=\"all\" aria-pressed=\"true\">All</button><button type=\"button\" data-filter=\"native-trial\" aria-pressed=\"false\">Native</button><button type=\"button\" data-filter=\"scripted-capture\" aria-pressed=\"false\">Scripted</button><button type=\"button\" data-filter=\"synthetic-proposals\" aria-pressed=\"false\">Simulation</button><button type=\"button\" data-filter=\"training-fit\" aria-pressed=\"false\">Training</button></div>\n<div id=\"inbox\"><p class=\"empty\">No published summaries yet.</p></div><section class=\"notice\" id=\"tool-result\" hidden aria-live=\"polite\"></section></section>\n<aside class=\"aside\"><section class=\"notice\"><p class=\"kicker\">Reading a receipt</p><h3>Native</h3><p>Cedar chose the actions live.</p><h3>Scripted</h3><p>A teacher collected footage. It does not count as Cedar gameplay.</p><h3>Simulation</h3><p>Physics checks on proposed cases. It is not training.</p><h3>Training</h3><p>A candidate fit, not permission to replace the default.</p></section></aside></div>\n<footer id=\"status\">Weights, clips and raw logs are not synchronized. GPU work stays on Windows.</footer>\n</main><script>\n\"use strict\";\nconst labels={\"native-trial\":\"Native trial\",\"scripted-capture\":\"Scripted capture\",\"synthetic-proposals\":\"Simulation\",\"training-fit\":\"Training candidate\"};\nconst N=(t,s)=>{const x=document.createElement(t);x.textContent=String(s);return x};\nconst inbox=document.getElementById(\"inbox\"),result=document.getElementById(\"tool-result\"),status=document.getElementById(\"status\");\nconst send=(x)=>parent.postMessage(Object.assign({jsonrpc:\"2.0\"},x),\"*\");let filter=\"all\";\nconst fmt=new Intl.NumberFormat(\"en-US\");\nfunction counts(){const cards=[...inbox.querySelectorAll(\".run\")];document.getElementById(\"total\").textContent=cards.length;document.getElementById(\"native-count\").textContent=cards.filter(x=>x.dataset.kind===\"native-trial\").length;document.getElementById(\"review-count\").textContent=cards.filter(x=>x.dataset.status===\"review-only\").length;let shown=0;for(const card of cards){card.hidden=filter!==\"all\"&&card.dataset.kind!==filter;if(!card.hidden)shown++}const e=inbox.querySelector(\".empty\");if(e){e.hidden=shown>0;e.textContent=cards.length?\"No receipts in this category.\":\"No published summaries yet.\"}}\nfunction card(r){const d=N(\"details\",\"\");d.className=\"run\";d.dataset.kind=r.kind;d.dataset.status=r.status;const s=N(\"summary\",\"\");const label=N(\"span\",labels[r.kind]??r.kind);label.className=\"run-label\";const count=N(\"span\",fmt.format(r.passed)+\" / \"+fmt.format(r.attempted));count.className=\"ratio\";const title=N(\"span\",r.id);title.className=\"run-name\";s.append(label,count,title);const b=N(\"div\",\"\");b.className=\"body\";b.append(N(\"p\",r.status+\" · \"+r.finished_at),N(\"p\",\"Duration: \"+fmt.format(Math.round(r.seconds))+\" seconds\"));const h=N(\"p\",\"SHA-256: \"+r.artifact_sha256);h.className=\"hash\";b.append(h);d.append(s,b);return d}\nfunction fill(rows){const blank=N(\"p\",\"\");blank.className=\"empty\";inbox.replaceChildren(...rows.map(card),blank);counts()}\nfunction metric(d,k,v){const n=N(\"div\",\"\");n.append(N(\"dt\",k),N(\"dd\",v));d.append(n)}\nfunction render(v){if(!v)return;if(Array.isArray(v.receipts))fill(v.receipts);else if(v.error){result.hidden=false;result.replaceChildren(N(\"h2\",\"Review stopped\"),N(\"p\",v.error))}else if(v.view===\"comparison\"||v.view===\"manifest\"){const d=N(\"dl\",\"\");if(v.view===\"comparison\"){metric(d,\"Baseline\",v.baseline_success);metric(d,\"Candidate\",v.candidate_success);metric(d,\"Scored per arm\",v.scored_per_arm);metric(d,\"Change\",v.delta)}else{metric(d,\"Records\",v.record_count);metric(d,\"Flags\",v.flag_count);for(const [k,n] of Object.entries(v.declared_stages))metric(d,k,n)}result.hidden=false;result.replaceChildren(N(\"h2\",v.view===\"comparison\"?\"Paired comparison\":\"Dataset summary\"),d);if(v.flags?.length){const list=N(\"ul\",\"\");for(const x of v.flags.slice(0,12))list.append(N(\"li\",x.id+\": \"+x.reason));result.append(list)}}if(v.evidence_status)status.textContent=v.evidence_status}\nfor(const b of document.querySelectorAll(\"[data-filter]\"))b.addEventListener(\"click\",()=>{filter=b.dataset.filter;for(const x of document.querySelectorAll(\"[data-filter]\"))x.setAttribute(\"aria-pressed\",String(x===b));counts()});counts();\naddEventListener(\"message\",e=>{if(e.source!==parent||!e.data||e.data.jsonrpc!==\"2.0\")return;const m=e.data;if(m.id===1&&m.result)send({method:\"ui/notifications/initialized\"});if(m.method===\"ui/notifications/tool-result\"){const a=m.params;try{render(a.structuredContent??JSON.parse(a.content[0].text))}catch{status.textContent=\"No supported result was provided.\"}}});if(parent!==window){send({id:1,method:\"ui/initialize\",params:{appInfo:{name:\"Cedar Research Workbench\",version:\"0.4.0\"},appCapabilities:{},protocolVersion:\"2026-01-26\"}});if(typeof ResizeObserver===\"function\")new ResizeObserver(()=>send({method:\"ui/notifications/size-changed\",params:{height:Math.ceil(document.body.getBoundingClientRect().height),width:Math.ceil(document.body.getBoundingClientRect().width)}})).observe(document.body)}\n</script></body></html>";

const receiptProps={id:{type:"string"},kind:{type:"string",enum:["synthetic-proposals","scripted-capture","native-trial","training-fit"]},status:{type:"string",enum:["review-only","native-observed","candidate-only"]},finished_at:{type:"string"},attempted:{type:"integer"},passed:{type:"integer"},artifact_sha256:{type:"string"},seconds:{type:"number"}};
const inboxTools=[
 tool("list_run_inbox","Read recent immutable, sanitized Cedar run summaries. Never launches work.",{},true),
 tool("get_inbox_receipt","Read one sanitized Cedar summary by ID.",{id:{type:"string"}},true),
 {...tool("record_run_receipt","Save an approved, independently checked summary to the owner's private run inbox. Never send paths, raw logs, artifacts, private prompts, or additional fields.",{receipt:schema(receiptProps)}),annotations:{readOnlyHint:false,openWorldHint:false,destructiveHint:false,idempotentHint:true}}
];
async function hostedCall(x,db){
 if(!db||!obj(x)||!Object.hasOwn(x,"id"))return respond(x);
 if(x.method==="tools/list")return {jsonrpc:"2.0",id:x.id,result:{tools:[...tools,...inboxTools]}};
 if(x.method!=="tools/call")return respond(x);
 const p=x.params??{},a=p.arguments??{};
 let r;try{
  if(p.name==="open_research_console"&&keys(a,[])){
   const d=await readInbox(db);r=text({view:"home",title:"Cedar Research Workbench",receipts:d});
  }else if(p.name==="list_run_inbox"&&keys(a,[]))r=text({view:"home",receipts:await readInbox(db)});
  else if(p.name==="get_inbox_receipt"&&keys(a,["id"]))r=text({view:"home",receipts:[await oneReceipt(db,a.id)]});
  else if(p.name==="record_run_receipt"&&keys(a,["receipt"]))r=text({receipt:await recordReceipt(db,a.receipt)});
  else return respond(x);
 }catch(e){
  const msg=/^(Receipt |Invalid |Run kind |Use a valid |Missing artifact |No receipt |Limit )/.test(e.message)?e.message:"The private inbox could not complete this request.";
  r=text({error:msg},true);
 }
 return {jsonrpc:"2.0",id:x.id,result:r};
}
const escapeHTML=(x)=>String(x).replace(/[&<>"']/g,(c)=>({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"})[c]);
function renderInbox(rows){
 const labels={"native-trial":"Native trial","scripted-capture":"Scripted capture","synthetic-proposals":"Simulation","training-fit":"Training candidate"};
 const fmt=new Intl.NumberFormat("en-US");
 const esc=escapeHTML;
 return '<div id="inbox">'+rows.map(r=>'<details class="run" data-kind="'+esc(r.kind)+'" data-status="'+esc(r.status)+'"><summary><span class="run-label">'+esc(labels[r.kind])+'</span><span class="ratio">'+fmt.format(r.passed)+' / '+fmt.format(r.attempted)+'</span><span class="run-name">'+esc(r.id)+'</span></summary><div class="body"><p>'+esc(r.status)+' · '+esc(r.finished_at)+'</p><p>Duration: '+fmt.format(Math.round(r.seconds))+' seconds</p><p class="hash">SHA-256: '+esc(r.artifact_sha256)+'</p></div></details>').join('')+'<p class="empty"'+(rows.length?' hidden':'')+'>No published summaries yet.</p></div>';
}
const response=(x,status=200)=>new Response(JSON.stringify(x),{status,headers:{"content-type":"application/json; charset=utf-8","cache-control":"no-store"}});
export default {async fetch(request,env={}){
 const u=new URL(request.url);
 if(request.method==="GET"&&u.pathname==="/"){let page=view;if(env.DB&&request.headers.get("oai-authenticated-user-id")){try{page=view.replace(/<div id="inbox">.*?<\/div>/,renderInbox(await readInbox(env.DB)))}catch{}}return new Response(page,{headers:{"content-type":"text/html; charset=utf-8","cache-control":"no-store","x-content-type-options":"nosniff","content-security-policy":"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'self'"}});}
 if(u.pathname!=="/mcp")return response({error:"not found"},404);
 if(request.method!=="POST")return response({error:"use POST"},405);
 if(!request.body)return response({error:"missing body"},400);
 const reader=request.body.getReader();let chunks=[],n=0;
 try{
  while(true){const {value,done}=await reader.read();if(done)break;n+=value.byteLength;if(n>1024*1024){await reader.cancel();return response({error:"payload too large"},413)}chunks.push(value);}
  const data=new Uint8Array(n);let i=0;for(const part of chunks){data.set(part,i);i+=part.length}
  const x=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(data));
  if(x?.method==="tools/call"&&!request.headers.get("oai-authenticated-user-id"))return response({error:"sign in through the private Site"},401);
  const result=await hostedCall(x,env.DB);
  return result===null?new Response(null,{status:202}):response(result);
 }catch{return response({jsonrpc:"2.0",id:null,error:{code:-32700,message:"Invalid JSON"}},400)}
}};
