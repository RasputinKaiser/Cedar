"""No training: check what the free decoder and its scorer actually received."""
import ast, collections,json,re
from pathlib import Path
from tokenizers import Tokenizer
out=Path(__file__).resolve().parent
lab=out.parent.parent
root=lab/'benchmarks/native-252m-order-dec17'
tok=Tokenizer.from_file(str(lab/'native-width-dec17/tokenizer.json'))
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def read(path):return json.loads(path.read_text(encoding='utf-8'))
cases=read(root/'frozen-eval.json') if (root/'frozen-eval.json').exists() else None
main=read(root/'composed-raw.json')
familiar=read(root/'composed-familiar-format-raw.json')
old=read(lab/'benchmarks/native-252m-sft-dec17/after.json')
def test(rows):
 findings=[]; buckets=collections.Counter(); signals=collections.Counter()
 for r in rows:
  p=r['prefix']; y=r['gold']; reply=r['completion']; status=r['verdict'][0]
  joined=enc(p+y); split=enc(p)+enc(y)
  splits=[len(enc(p)),len(enc(y))]
  if joined!=split:
   start=next((i for i,(x,j) in enumerate(zip(joined,split)) if x!=j),min(len(joined),len(split)))
   findings.append(dict(group=r['group'],first_index=start,gold_tokens_joined=joined[max(0,start-2):start+6],
    gold_tokens_split=split[max(0,start-2):start+6],prefix_suffix=p[-38:],answer_start=y[:41],token_counts=splits))
  if status.startswith('unsupported:'):
   reason=status.split(':',1)[1]
   if re.search(r'\\bline \\d',reason):reason='syntax_error'
   buckets[reason]+=1
  else:buckets[status]+=1
  signals['generated_marker']+=bool(re.search(r'\n\s*###(?:\s|$)',reply))
  signals['non_indented_first_line']+=bool(re.match(r'[^\\s]',reply))
  signals['generated_second_function']+=bool(re.search(r'(?m)^def ',reply))
 return dict(rows=len(rows),seam_mismatches=len(findings),buckets=dict(buckets),signals=dict(signals),examples=findings[:3])
r={'tokenizer':{'unk':tok.token_to_id('<unk>'),'doc':tok.token_to_id('<doc>'),'separate_eos':tok.token_to_id('<eos>')},
 'order_familiar':test(familiar),'order_novel':test([x for x in main if x['panel']=='unseen_pairs']),
 'original_function_fit':dict(collections.Counter(x['judge'][0] for x in old['unseen'])),
 'implementation':'Native test generator masks IDs 0 and 1, always generates a fixed token budget, then clips first ### marker. Fitter explicitly encodes prompt and response separately. Joint encoding differences alone are not proof of a train/eval mismatch.'}
(out/'measured.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(r))
