
"""Run a trusted local paired benchmark and validate its evidence contract."""
import argparse,hashlib,json,math,re,subprocess,sys,time
from pathlib import Path
HEX=re.compile(r"[0-9a-f]{64}\Z")
def need(ok,msg):
 if not ok:raise ValueError(msg)
def ishash(v):return isinstance(v,str) and bool(HEX.fullmatch(v))
def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def write(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
def compare(a,b,native):
 need(a.get("arm")=="baseline" and b.get("arm")=="candidate","arm identity/order")
 for fld in ("protocol_sha256","dataset_sha256","holdout_sha256","hardware","dtype","budget"):
  need(fld in a and fld in b and a[fld]==b[fld],"unmatched "+fld)
  if fld.endswith("_sha256"):need(ishash(a[fld]),"bad "+fld)
 need(isinstance(a["budget"],dict) and a["budget"] and all(type(v) in (float,int) and math.isfinite(v) and v>0 for v in a["budget"].values()),"invalid budget")
 def rows(r):
  out={}
  for x in r["cases"]:
   need(isinstance(x,dict),"broken case")
   i=x.get("id");need(isinstance(i,str) and i and i not in out and type(x.get("seed")) is int,"invalid cohort ID or seed")
   need(type(x.get("setup_ok")) is bool and type(x.get("success")) is bool and ishash(x.get("artifact_sha256")),"missing case evidence")
   if not x["setup_ok"]:need(not x["success"],"setup failure reported as success")
   if native and x["setup_ok"]:
    need(x.get("controller")=="native_model" and x.get("fallback") is False and x.get("oracle_used",False) is False and type(x.get("live_actions")) is int and x["live_actions"]>0,"not a native case: "+i)
   out[i]=x
  need(bool(out),"empty cohort")
  return out
 aa,bb=rows(a),rows(b)
 need({i:x["seed"] for i,x in aa.items()}=={i:x["seed"] for i,x in bb.items()},"unmatched cohort or seed")
 valid=[i for i in aa if aa[i]["setup_ok"] and bb[i]["setup_ok"]]
 improved=sum(not aa[i]["success"] and bb[i]["success"] for i in valid)
 regressed=sum(aa[i]["success"] and not bb[i]["success"] for i in valid)
 return dict(paired_n=len(valid),excluded_setup_n=len(aa)-len(valid),excluded_setup_ids=sorted(set(aa)-set(valid)),baseline_success=sum(aa[i]["success"] for i in valid),candidate_success=sum(bb[i]["success"] for i in valid),improved=improved,regressed=regressed,scope="matched local receipts; controller declarations require trustworthy observation")
def contained(base,value):
 p=(base/value).resolve();need(p.is_relative_to(base) and p.is_file(),"missing or escaped path")
 return p
def run(planfile,approved,out):
 need(sha(planfile)==approved,"approved plan hash mismatch")
 pp=json.loads(planfile.read_text(encoding="utf-8-sig"));base=planfile.resolve().parent
 driver=contained(base,pp["driver"]);need(driver.suffix==".py" and sha(driver)==pp["driver_sha256"],"trusted driver hash mismatch")
 cohort=contained(base,pp["cohort"]);need(sha(cohort)==pp["cohort_sha256"],"frozen cohort hash mismatch")
 need(type(pp["native"]) is bool,"missing native mode")
 need(type(pp["timeout_s"]) is int and 1<=pp["timeout_s"]<=86400,"timeout out of range")
 out.mkdir(parents=True,exist_ok=False)
 runs={};records=[]
 for arm in ("baseline","candidate"):
  need(sha(driver)==pp["driver_sha256"] and sha(cohort)==pp["cohort_sha256"],"inputs changed during experiment")
  w=out/arm;w.mkdir(); reply=w/"driver.json"
  argv=[sys.executable,str(driver),"--arm",arm,"--cohort",str(cohort),"--output",str(reply)]
  st=time.perf_counter();rec=dict(arm=arm,argv=argv,python=sys.version.split()[0],run_kind="local approved driver")
  with (w/"stdout.log").open("wb") as so,(w/"stderr.log").open("wb") as se:
   try:rec["returncode"]=subprocess.run(argv,cwd=w,stdin=subprocess.DEVNULL,stdout=so,stderr=se,timeout=pp["timeout_s"],check=False).returncode
   except subprocess.TimeoutExpired:rec["error"]="timeout"
  rec["wall_s"]=time.perf_counter()-st;records.append(rec);write(out/"attempts.json",records)
  need(rec.get("returncode")==0 and reply.is_file(),"failed arm; see attempts.json")
  ar=json.loads(reply.read_text(encoding="utf8"));need(ar.get("holdout_sha256")==pp["cohort_sha256"],"driver did not bind the frozen cohort")
  for c in ar["cases"]:
   ev=contained(w,c["artifact_path"]);need(sha(ev)==c["artifact_sha256"],"case artifact hash mismatch")
  rec["driver_report_sha256"]=sha(reply);write(out/"attempts.json",records);runs[arm]=ar
 result=compare(runs["baseline"],runs["candidate"],pp["native"])
 result.update(plan_sha256=approved,driver_sha256=pp["driver_sha256"],cohort_sha256=pp["cohort_sha256"],attempts=records)
 write(out/"paired-receipt.json",result);return result
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--plan",required=True,type=Path);p.add_argument("--approved-plan-sha256",required=True);p.add_argument("--out",required=True,type=Path);a=p.parse_args()
 try:
  result=run(a.plan.resolve(),a.approved_plan_sha256,a.out.resolve())
 except (ValueError,TypeError,KeyError,OSError) as e:
  print(json.dumps({"error":str(e)}));return 1
 print(json.dumps(result,indent=2));return 0
if __name__=="__main__":sys.exit(main())

