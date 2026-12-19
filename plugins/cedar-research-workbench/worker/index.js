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
const view="<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Cedar Research Workbench</title><style>\n:root{color-scheme:light dark;--ink:#183226;--muted:#466254;--base:#eef5ed;--surface:#f9fcf8;--line:#c3d8c8;--accent:#296548}@media(prefers-color-scheme:dark){:root{--ink:#eaf3ee;--muted:#a9c1b2;--base:#14241c;--surface:#1a3024;--line:#3e5e4c;--accent:#acdfb8}}*{box-sizing:border-box}body{margin:0;background:var(--base);color:var(--ink);font:16px/1.5 system-ui,sans-serif}main{max-width:680px;margin:auto;padding:16px}header{padding:5px 0 12px}h1{font-size:clamp(1.5rem,5vw,2.15rem);margin:2px 0}.brand{font-size:.88rem;font-weight:800;color:var(--accent);letter-spacing:.07em;text-transform:uppercase}.sub{color:var(--muted);margin:4px 0 0}section{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px;margin:8px 0}h2{font-size:1.1rem;margin:0 0 8px}ul{margin:4px 0 0;padding-left:22px}li+li{margin-top:8px}dl{display:flex;flex-wrap:wrap;gap:9px;margin:0}dl div{padding:8px 10px;border:1px solid var(--line);border-radius:8px}dt{font-size:.88rem;color:var(--muted)}dd{font-size:1.3rem;margin:0;font-weight:700}.status{font-size:.9rem;color:var(--muted);padding:0 2px}.error{font-weight:700}pre{white-space:pre-wrap;overflow-wrap:anywhere}button{color:var(--ink);background:var(--surface);border:1px solid var(--line);font:inherit;font-weight:700;border-radius:8px;padding:8px;cursor:pointer}button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}\ndetails{border-top:1px solid var(--line);padding:8px 0;overflow-wrap:anywhere}summary{cursor:pointer;font-weight:700}</style></head><body><main><header><p class=\"brand\">Cedar · Research tools</p><h1>Cedar Research Workbench</h1><p class=\"sub\">Review the evidence without sending your project files or reaching into your PC.</p></header><section id=\"inbox\"><h2>Run inbox</h2><p class=\"sub\">No summary loaded yet.</p></section><section id=\"result\" aria-live=\"polite\"><h2>Evidence review</h2><ul><li><b>Dataset summary:</b> flag split overlaps and missing receipt digests.</li><li><b>Paired run comparison:</b> check that both arms used the same cohort and report the difference.</li></ul></section><p class=\"status\" id=\"status\">Use the plugin in ChatGPT or attach its MCP tools to a supported harness. Windows execution stays local.</p></main><script>\n\"use strict\";const N=(t,s)=>{const x=document.createElement(t);x.textContent=String(s);return x};const result=document.getElementById(\"result\"),status=document.getElementById(\"status\");const send=(m)=>parent.postMessage(Object.assign({jsonrpc:\"2.0\"},m),\"*\");const metric=(d,k,v)=>{const n=N(\"div\",\"\");n.append(N(\"dt\",k),N(\"dd\",v));d.append(n)};\nfunction render(v){if(!v)return;if(Array.isArray(v.receipts)){const box=document.getElementById(\"inbox\");box.replaceChildren(N(\"h2\",\"Run inbox\"));if(!v.receipts.length)box.append(N(\"p\",\"No published summaries yet.\"));for(const r of v.receipts){const d=N(\"details\",\"\"),s=N(\"summary\",r.id+\" · \"+r.passed+\" / \"+r.attempted);d.append(s,N(\"p\",r.kind+\" · \"+r.status+\" · \"+r.finished_at,\"sub\"),N(\"p\",\"Artifact SHA-256: \"+r.artifact_sha256,\"sub\"));box.append(d)}}if(v.error){result.replaceChildren(N(\"h2\",\"Review stopped\"),N(\"p\",v.error));return}if(v.view===\"comparison\"){const d=N(\"dl\",\"\");metric(d,\"Baseline\",v.baseline_success);metric(d,\"Candidate\",v.candidate_success);metric(d,\"Scored per arm\",v.scored_per_arm);metric(d,\"Change\",v.delta);result.replaceChildren(N(\"h2\",\"Paired comparison\"),d)}else if(v.view===\"manifest\"){const d=N(\"dl\",\"\");metric(d,\"Records\",v.record_count);metric(d,\"Flags\",v.flag_count);for(const [k,n] of Object.entries(v.declared_stages))metric(d,k,n);result.replaceChildren(N(\"h2\",\"Dataset summary\"),d);if(v.flags?.length){const ul=N(\"ul\",\"\");for(const x of v.flags.slice(0,12))ul.append(N(\"li\",x.id+\": \"+x.reason));result.append(ul)}}if(v.evidence_status)status.textContent=v.evidence_status}\naddEventListener(\"message\",e=>{if(e.source!==parent||!e.data||e.data.jsonrpc!==\"2.0\")return;const m=e.data;if(m.id===1&&m.result)send({method:\"ui/notifications/initialized\"});if(m.method===\"ui/notifications/tool-result\"){const a=m.params;try{render(a.structuredContent??JSON.parse(a.content[0].text))}catch{status.textContent=\"No supported result was provided.\"}}});if(parent!==window){send({id:1,method:\"ui/initialize\",params:{appInfo:{name:\"Cedar Research Workbench\",version:\"0.4.0\"},appCapabilities:{},protocolVersion:\"2026-01-26\"}});if(typeof ResizeObserver===\"function\")new ResizeObserver(()=>send({method:\"ui/notifications/size-changed\",params:{height:Math.ceil(document.body.getBoundingClientRect().height),width:Math.ceil(document.body.getBoundingClientRect().width)}})).observe(document.body)}\n</script></body></html>";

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
 return '<section id="inbox"><h2>Run inbox</h2>'+(!rows.length?'<p class="sub">No published summaries yet.</p>':rows.map(r=>'<details><summary>'+escapeHTML(r.id)+' · '+r.passed+' / '+r.attempted+'</summary><p class="sub">'+escapeHTML(r.kind)+' · '+escapeHTML(r.status)+' · '+escapeHTML(r.finished_at)+'</p><p class="sub">Artifact SHA-256: '+escapeHTML(r.artifact_sha256)+'</p></details>').join(''))+'</section>';
}
const response=(x,status=200)=>new Response(JSON.stringify(x),{status,headers:{"content-type":"application/json; charset=utf-8","cache-control":"no-store"}});
export default {async fetch(request,env={}){
 const u=new URL(request.url);
 if(request.method==="GET"&&u.pathname==="/"){let page=view;if(env.DB&&request.headers.get("oai-authenticated-user-id")){try{page=view.replace(/<section id="inbox">.*?<\/section>/,renderInbox(await readInbox(env.DB)))}catch{}}return new Response(page,{headers:{"content-type":"text/html; charset=utf-8","cache-control":"no-store","x-content-type-options":"nosniff","content-security-policy":"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'self'"}});}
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
