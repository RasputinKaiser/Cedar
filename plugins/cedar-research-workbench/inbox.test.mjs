import {test} from "node:test";
import assert from "node:assert/strict";
import {validateReceipt,recordReceipt,readInbox} from "./inbox.js";
const good={id:"qwen-volume-v2",kind:"synthetic-proposals",status:"review-only",finished_at:"2026-12-19T06:11:15Z",attempted:2141,passed:1323,artifact_sha256:"a".repeat(64),seconds:551};
class DB{
 constructor(){this.rows=new Map()}
 prepare(sql){let args=[];return {
  bind(...a){args=a;return this},
  run:async()=>{assert.match(sql,/INSERT OR IGNORE/);const [id,,payload]=args;if(!this.rows.has(id))this.rows.set(id,payload);return {success:true}},
  first:async()=>this.rows.has(args[0])?{payload:this.rows.get(args[0])}:null,
  all:async()=>({results:[...this.rows.values()].map(payload=>({payload}))})
 }}
}
test("valid receipt, explicit source, finite counters",()=>assert.deepEqual(validateReceipt(good),good));
test("no raw logs, paths, clips or tokens accepted",()=>{for(const key of ["raw_log","path","clip","token","dataset_rows"])assert.throws(()=>validateReceipt({...good,[key]:"private"}));assert.throws(()=>validateReceipt({...good,id:"C:/private.txt"}))});
test("rejects impossible counts and distinguishes native from scripted",()=>{assert.throws(()=>validateReceipt({...good,passed:9000}));assert.throws(()=>validateReceipt({...good,status:"native-observed"}));assert.throws(()=>validateReceipt({...good,finished_at:"2026-02-31T06:11:15Z"}))});
test("immutable idempotency plus bounded summary list",async()=>{const d=new DB();await recordReceipt(d,good);await recordReceipt(d,{...good});await assert.rejects(recordReceipt(d,{...good,passed:5}),/differs/);assert.deepEqual(await readInbox(d,8),[good])});
test("labeled gameplay snapshot cannot self-assert native without receipt ID and mode",()=>{assert.throws(()=>validateReceipt({...good,kind:"scripted-capture",status:"native-observed"}));assert.throws(()=>validateReceipt({...good,artifact_sha256:""}))});
