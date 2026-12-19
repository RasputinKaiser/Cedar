const fields=["id","kind","status","finished_at","attempted","passed","artifact_sha256","seconds"];
const kinds={"synthetic-proposals":["review-only"],"scripted-capture":["review-only"],"native-trial":["native-observed"],"training-fit":["candidate-only"]};
function assert(ok,msg){if(!ok)throw Error(msg)}
export function validateReceipt(r){
 assert(r&&typeof r==="object"&&!Array.isArray(r)&&Object.keys(r).length===fields.length&&fields.every(k=>Object.hasOwn(r,k)),"Receipt permits only eight summary fields.");
 assert(typeof r.id==="string"&&/^[a-z0-9][a-z0-9-]{0,79}$/.test(r.id),"Invalid receipt ID.");
 assert(typeof r.kind==="string"&&typeof r.status==="string"&&Object.hasOwn(kinds,r.kind)&&kinds[r.kind].includes(r.status),"Run kind and result label disagree.");
 const d=new Date(r.finished_at);
 assert(typeof r.finished_at==="string"&&/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/.test(r.finished_at)&&Number.isFinite(d.valueOf())&&d.toISOString().replace(".000Z","Z")===r.finished_at,"Use a valid UTC completion time.");
 assert(Number.isSafeInteger(r.attempted)&&r.attempted>0&&r.attempted<=1e10&&Number.isSafeInteger(r.passed)&&r.passed>=0&&r.passed<=r.attempted,"Invalid result counts.");
 assert(Number.isFinite(r.seconds)&&r.seconds>=0&&r.seconds<=31536000,"Invalid duration.");
 assert(typeof r.artifact_sha256==="string"&&/^[a-f0-9]{64}$/.test(r.artifact_sha256),"Missing artifact digest.");
 return Object.fromEntries(fields.map(k=>[k,r[k]]));
}
export async function recordReceipt(db,input){
 const r=validateReceipt(input),payload=JSON.stringify(r);
 await db.prepare("INSERT OR IGNORE INTO run_receipts (id, finished_at, payload) VALUES (?, ?, ?)").bind(r.id,r.finished_at,payload).run();
 const found=await db.prepare("SELECT payload FROM run_receipts WHERE id = ?").bind(r.id).first();
 assert(found?.payload===payload,"Receipt ID already exists; stored summary differs.");
 return r;
}
export async function readInbox(db,limit=12){
 assert(Number.isSafeInteger(limit)&&limit>=1&&limit<=50,"Limit must be between 1 and 50.");
 const out=await db.prepare("SELECT payload FROM run_receipts ORDER BY finished_at DESC, id DESC LIMIT ?").bind(limit).all();
 return out.results.map(r=>validateReceipt(JSON.parse(r.payload)));
}
export async function oneReceipt(db,id){
 assert(typeof id==="string"&&/^[a-z0-9][a-z0-9-]{0,79}$/.test(id),"Invalid receipt ID.");
 const hit=await db.prepare("SELECT payload FROM run_receipts WHERE id = ?").bind(id).first();
 assert(hit,"No receipt with that ID.");
 return validateReceipt(JSON.parse(hit.payload));
}
