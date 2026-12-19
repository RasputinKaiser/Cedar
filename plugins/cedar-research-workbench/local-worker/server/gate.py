"""Fail-closed, local Cedar data audit; no network, writes or training side effects."""
import argparse,collections,hashlib,json,math,re,sys,unicodedata
from pathlib import Path
STAGES=("proposed","downloaded","verified","trained")
HEX=re.compile(r"[0-9a-f]{64}\Z")
MAX_FILE=32*1024*1024
def need(ok,reason):
 if not ok:raise ValueError(reason)
def digest(x):return hashlib.sha256(x).hexdigest()
def nonempty(x):return isinstance(x,str) and bool(x.strip())
def file_bytes(root,spec,purpose):
 need(isinstance(spec,dict) and set(spec)=={"path","sha256"},purpose+" descriptor")
 key=spec["path"]; h=spec["sha256"]
 need(nonempty(key) and "/" not in key[:1] and "\\" not in key and not re.match(r"^[A-Za-z]:",key) and ".." not in key.split("/"),purpose+" path")
 need(isinstance(h,str) and HEX.fullmatch(h),purpose+" hash syntax")
 p=(root/key).resolve()
 need(p.is_relative_to(root) and p.is_file(),purpose+" path or missing file")
 need(p.stat().st_size<=MAX_FILE,purpose+" exceeds per-file byte limit")
 raw=p.read_bytes()
 need(digest(raw)==h,purpose+" hash mismatch")
 return raw
def shingles(raw):
 s=unicodedata.normalize("NFKC",raw.decode("utf-8")).casefold()
 w=re.findall(r"\w+",s)[:20000]
 return set(zip(w,w[1:],w[2:]))
def check_record(root,r,lock):
 stage=r.get("stage");need(stage in STAGES,"unknown stage")
 if stage=="proposed":
  need(not ({"payload","evidence","training_evidence"}&r.keys()),"proposed record claims artifact evidence")
  return None
 raw=file_bytes(root,r.get("payload"),"payload")
 if stage=="downloaded":
  need(not ({"evidence","training_evidence"}&r.keys()),"downloaded record claims verification evidence")
  return None
 need(r.get("split") in ("review","train","dev","held"),"invalid split")
 need(r.get("kind") in ("text","synthetic","gameplay","measured","video","code"),"invalid kind")
 need(all(nonempty(r.get(k)) for k in ("group","family","revision","rights")),"missing provenance")
 need([r["family"],r["revision"],r["rights"]] in lock["approvals"],"missing source approval")
 require_split=lock["groups"].get(r["group"])
 need(require_split is None or r["split"]==require_split,"sealed group mismatch")
 need(r["split"] not in ("held","dev") or require_split==r["split"],"held/dev group absent from lock")
 if r["split"]=="train":
  need(r["family"] not in lock["families"],"sealed family leak")
  need(r["payload"]["sha256"] not in lock["sha256"],"sealed hash leak")
 if r["kind"] in ("synthetic","gameplay"):
  e=r.get("evidence")
  need(isinstance(e,dict) and lock["synthetic_receipts"].get(r["id"])==e.get("sha256"),"missing pinned synthetic/observational receipt")
  v=json.loads(file_bytes(root,e,"outcome evidence"))
  need(isinstance(v,dict) and v.get("independent") is True and v.get("payload_sha256")==r["payload"]["sha256"],"outcome evidence binding or independence")
  need("expected" in r and "outcome" in v and r["expected"]==v["outcome"],"outcome mismatch")
 if stage=="trained":
  e=r.get("training_evidence")
  need(r["split"]=="train" and isinstance(e,dict) and lock["training_receipts"].get(r["id"])==e.get("sha256"),"missing pinned training receipt")
  v=json.loads(file_bytes(root,e,"training receipt"))
  need(isinstance(v,dict) and v.get("payload_sha256")==r["payload"]["sha256"] and type(v.get("exposures")) is int and v["exposures"]>0,"invalid training receipt counts")
  h,j=v.get("checkpoint_before"),v.get("checkpoint_after")
  need(isinstance(h,str) and isinstance(j,str) and HEX.fullmatch(h) and HEX.fullmatch(j) and h!=j,"training receipt: checkpoint state did not change")
 elif "training_evidence" in r:
  raise ValueError("training receipt attached outside trained stage")
 return shingles(raw) if r["kind"] in ("text","code") else None
def audit(root,rows,lock):
 root=Path(root).resolve()
 for k,t in (("groups",dict),("sha256",list),("families",list),("approvals",list),("synthetic_receipts",dict),("training_receipts",dict)):
  need(isinstance(lock.get(k),t),"invalid lock field: "+k)
 ids=collections.Counter(r.get("id") for r in rows if isinstance(r,dict) and isinstance(r.get("id"),str))
 staged=[];results=[]
 for r in rows:
  id=r.get("id") if isinstance(r,dict) else None
  try:
   need(nonempty(id) and ids[id]==1,"missing or duplicate ID")
   sig=check_record(root,r,lock)
   item=dict(id=id,stage=r["stage"]); results.append(item);staged.append((r,item,sig))
  except (ValueError,TypeError,KeyError,OSError) as x:results.append(dict(id=id,stage="rejected",error=str(x)))
 sealed=[x for x in staged if x[0].get("split") in ("dev","held") and x[1]["stage"]=="verified"]
 held_groups={r["group"] for r,_,_ in sealed}
 held_sources={r["family"] for r,_,_ in sealed}
 held_sha={r["payload"]["sha256"] for r,_,_ in sealed}
 index=collections.defaultdict(set)
 signatures=[s for _,_,s in sealed if s]
 for i,s in enumerate(signatures):
  for sh in s:index[sh].add(i)
 known=set();sim_cases=set()
 for r,item,sig in sorted(staged,key=lambda x:x[1]["id"]):
  if item["stage"] not in ("verified","trained") or r["split"] not in ("train","review"):continue
  h=r["payload"]["sha256"]; reason=None
  if r["split"]=="train":
   if r["group"] in held_groups:reason="held group leak"
   elif r["family"] in held_sources:reason="held family leak"
   elif h in held_sha:reason="held exact duplicate"
   elif sig and any(len(sig & signatures[i])/len(sig | signatures[i])>=.65 for i in {i for sh in sig for i in index[sh]}):reason="held near duplicate (3-token shingles)"
  if not reason and h in known:reason="exact duplicate candidate"
  bin_id=r.get("physics_bin")
  if not reason and bin_id is not None:
   if not nonempty(bin_id):reason="invalid physics bin"
   elif bin_id in sim_cases:reason="near duplicate physics bin"
  if reason:item.update(stage="rejected",error=reason)
  else:
   known.add(h)
   if bin_id is not None:sim_cases.add(bin_id)
 counts={k:sum(x["stage"]==k for x in results) for k in (*STAGES,"rejected")}
 return dict(counts=counts,trainable=sum(r.get("split")=="train" and item["stage"] in ("verified","trained") for r,item,_ in staged),rows=results,near_duplicate_method="NFKC+casefold 3-token word Jaccard >= 0.65, first 20000 tokens; not a semantic or unseen-data guarantee")
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--lock",type=Path,required=True);p.add_argument("--lock-sha256",required=True)
 a=p.parse_args()
 try:
  locked=a.lock.read_bytes();need(digest(locked)==a.lock_sha256,"independent review lock hash mismatch")
  rows=[json.loads(s) for s in a.manifest.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
  result=audit(a.root,rows,json.loads(locked));result["lock_sha256"]=a.lock_sha256
 except (ValueError,TypeError,OSError) as e:print(json.dumps({"error":str(e)}));return 2
 print(json.dumps(result,indent=2));return 1 if result["counts"]["rejected"] else 0
if __name__=="__main__":sys.exit(main())

