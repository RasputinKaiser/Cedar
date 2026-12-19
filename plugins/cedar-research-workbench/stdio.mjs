import readline from 'node:readline';
import { respond } from './worker/index.js';
const rl=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
for await(const line of rl){
 if(Buffer.byteLength(line)>1024*1024){console.log(JSON.stringify({jsonrpc:"2.0",id:null,error:{code:-32600,message:"Input too large"}}));continue;}
 let result;try{result=respond(JSON.parse(line));}catch{result={jsonrpc:"2.0",id:null,error:{code:-32700,message:"Invalid JSON"}};}
 if(result!==null)console.log(JSON.stringify(result));
}