"""Cedar Research Workbench. Single transport: local, newline-framed stdio MCP."""
import json,os,re,sys,uuid
from pathlib import Path
import gate,matched
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["CEDAR_WORKBENCH_ROOT"]).resolve()
UI="ui://cedar-research-workbench/dashboard.html"
MIME="text/html;profile=mcp-app"
ID=re.compile(r"[a-z0-9][a-z0-9-]{0,79}\Z")
def need(condition,msg):
 if not condition:raise ValueError(msg)
def checked_id(s):
 need(isinstance(s,str) and bool(ID.fullmatch(s)),"invalid registry ID")
 return s
def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def registry():return read(ROOT/"registry.json")
def field(name,description):return dict(type="string",description=description)
def meta(name,desc,params=None,read_only=True,ui=False):
 x=dict(name=name,description=desc,inputSchema=dict(type="object",properties=params or {},required=list(params or {}),additionalProperties=False),annotations=dict(readOnlyHint=read_only,openWorldHint=False,destructiveHint=False,idempotentHint=read_only))
 if ui:x["_meta"]={"ui":{"resourceUri":UI}}
 return x
TOOLS={x["name"]:x for x in (
 meta("open_workbench","View registered local datasets, approved plans, and recent run receipts.",ui=True),
 meta("audit_dataset","Recheck an existing dataset against its pinned local ledger. No training or promotion.",{"dataset_id":field("dataset_id","Registered dataset ID")}),
 meta("inspect_plan","Preview a pinned local experiment and its scope. Does not run anything.",{"plan_id":field("plan_id","Registered plan ID")}),
 meta("run_paired_experiment","Run a registered trusted local plan only when the user explicitly requests that exact run. Inspect it first. Cannot accept commands or arbitrary file paths.",{"plan_id":field("plan_id","Registered plan ID"),"confirm":field("confirm","After user approval, exactly: run registered local plan")},False),
 meta("get_run_receipt","Read a verifier-generated receipt by run ID.",{"run_id":field("run_id","Workbench run ID")}),
 meta("list_recent_runs","List bounded local run summaries. No raw logs."),
)}
def location(bucket,id,entry,k):
 return matched.contained((ROOT/bucket/id).resolve(),entry[k])
def plans(reg,pid):
 checked_id(pid);entry=reg["plans"].get(pid);need(entry is not None,"plan not registered")
 path=location("plans",pid,entry,"manifest")
 need(matched.sha(path)==entry["sha256"],"registered plan changed")
 raw=read(path)
 return entry,path,raw
def saved_runs():
 d=ROOT/"runs"
 rows=[]
 for p in sorted(d.iterdir(),key=lambda p:p.stat().st_mtime,reverse=True)[:25]:
  if not p.is_dir() or not ID.fullmatch(p.name):continue
  rec=p/"workbench-receipt.json"
  if rec.is_file():
   try:
    doc=read(matched.contained(d,rec.relative_to(d)))
    rows.append({k:doc[k] for k in ("run_id","plan_id","paired_n","baseline_success","candidate_success","evidence_kind")})
   except (ValueError,KeyError,OSError,TypeError):continue
 return rows
def call(name,a):
 need(name in TOOLS and isinstance(a,dict),"unknown tool or bad arguments")
 need(set(a)==set(TOOLS[name]["inputSchema"]["required"]),"unexpected or missing arguments")
 reg=registry()
 if name=="open_workbench":
  return dict(title="Cedar Research Workbench",datasets=[dict(id=k,title=v["title"]) for k,v in sorted(reg["datasets"].items())],plans=[dict(id=k,title=v["title"]) for k,v in sorted(reg["plans"].items())],runs=saved_runs(),execution="Windows local only")
 if name=="list_recent_runs":return dict(runs=saved_runs())
 if name=="audit_dataset":
  did=checked_id(a["dataset_id"]);e=reg["datasets"].get(did);need(e is not None,"dataset not registered")
  manifest=location("datasets",did,e,"manifest");lock=location("datasets",did,e,"lock")
  need(matched.sha(lock)==e["lock_sha256"],"dataset lock changed")
  need(matched.sha(manifest)==e["manifest_sha256"],"dataset manifest changed")
  rows=[json.loads(x) for x in manifest.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
  res=gate.audit((ROOT/"datasets"/did).resolve(),rows,read(lock))
  return dict(dataset_id=did,counts=res["counts"],trainable=res["trainable"],rejections=[r for r in res["rows"] if r["stage"]=="rejected"][:20],scope=e["scope"])
 if name=="get_run_receipt":
  rid=checked_id(a["run_id"]);need(rid.startswith("run-"),"invalid run ID")
  r=read(matched.contained(ROOT/"runs",rid+"/workbench-receipt.json"))
  need(r["run_id"]==rid,"receipt mismatch")
  return {k:r[k] for k in ("run_id","plan_id","paired_n","excluded_setup_n","baseline_success","candidate_success","improved","regressed","evidence_kind","runtime_seconds","receipt_sha256")}
 pid=a["plan_id"]; e,path,raw=plans(reg,pid)
 preview=dict(plan_id=pid,title=e["title"],evidence_kind=e["evidence_kind"],native=raw["native"],execution=e["execution"],timeout_per_arm_s=raw["timeout_s"])
 if name=="inspect_plan":return preview
 need(a["confirm"]=="run registered local plan","explicit user approval required for this exact plan")
 need(e.get("allow_mcp_run") is True and e.get("execution")=="CPU only" and raw.get("timeout_s",0)<=45,"plan is not preapproved for MCP execution")
 rid="run-"+uuid.uuid4().hex
 lock=ROOT/"local-run.lock"
 try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
 except FileExistsError:raise ValueError("a registered run is already active")
 try:
  os.close(fd)
  out=ROOT/"runs"/rid
  r=matched.run(path,e["sha256"],out)
  result={k:r[k] for k in ("paired_n","excluded_setup_n","baseline_success","candidate_success","improved","regressed")}
  result.update(run_id=rid,plan_id=pid,evidence_kind=e["evidence_kind"],runtime_seconds=round(sum(x["wall_s"] for x in r["attempts"]),4),receipt_sha256=matched.sha(out/"paired-receipt.json"))
  matched.write(out/"workbench-receipt.json",result)
  return result
 finally:lock.unlink(missing_ok=True)
def result(obj,error=False):
 return dict(content=[dict(type="text",text=json.dumps(obj,ensure_ascii=True))],structuredContent=obj,**({"isError":True} if error else {}))
def rpc(method,p):
 if method=="initialize":
  version=p.get("protocolVersion")
  return dict(protocolVersion=version if version in ("2025-06-18","2025-11-25","2025-03-26","2024-11-05") else "2025-11-25",capabilities=dict(tools={},resources={}),serverInfo=dict(name="cedar-research-workbench",version="0.3.0"))
 if method=="ping":return {}
 if method=="tools/list":return dict(tools=list(TOOLS.values()))
 if method=="resources/list":return dict(resources=[dict(uri=UI,name="Cedar Research Workbench",mimeType=MIME)])
 if method=="resources/templates/list":return dict(resourceTemplates=[])
 if method=="resources/read" and p.get("uri")==UI:
  return dict(contents=[dict(uri=UI,mimeType=MIME,text=(HERE/"dashboard.html").read_text(encoding="utf-8-sig"),_meta={"ui":{"csp":{"connectDomains":[],"resourceDomains":[]}}})])
 if method=="tools/call":
  try:return result(call(p.get("name"),p.get("arguments",{})))
  except (ValueError,KeyError,TypeError,OSError) as e:return result(dict(error=str(e)),True)
 if method=="resources/read":raise ValueError("no such resource")
 raise NotImplementedError
def main():
 for line in sys.stdin:
  i=None
  try:
   x=json.loads(line);i=x.get("id");m=x["method"]
   if "id" not in x:continue
   reply=dict(jsonrpc="2.0",id=i,result=rpc(m,x.get("params") or {}))
  except NotImplementedError:reply=dict(jsonrpc="2.0",id=i,error=dict(code=-32601,message="Method not found"))
  except (ValueError,KeyError,TypeError,OSError,AttributeError) as e:reply=dict(jsonrpc="2.0",id=i,error=dict(code=-32602,message=str(e)))
  print(json.dumps(reply,ensure_ascii=True,allow_nan=False),flush=True)
if __name__=="__main__":main()

