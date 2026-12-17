"""Diagnostic scorecard. Structural recognizer is not a semantic judge."""
import ast,collections,json,re
from pathlib import Path
D=Path(__file__).resolve().parent
P=D.parent/'native-252m-order-dec17'
legacy=json.loads((P/'composed-familiar-format-raw.json').read_text())
roll=json.loads((D/'prefix-rollout.json').read_text())
def literal(n):
 if isinstance(n,ast.Constant) and type(n.value)==int:return n.value
 if isinstance(n,ast.UnaryOp):
  i=literal(n.operand)
  if i is not None and isinstance(n.op,(ast.UAdd,ast.USub)):return -i if isinstance(n.op,ast.USub) else i
 return None
def shape(n,bindings):
 if isinstance(n,ast.Name):return bindings.get(n.id,[])
 if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):
  p=shape(n.operand,bindings)
  return None if p is None else p+[('neg',None)]
 if isinstance(n,ast.BinOp):
  a,b=literal(n.left),literal(n.right)
  if b is not None:
   if isinstance(n.op,ast.Add):op,c='add',b
   elif isinstance(n.op,ast.Sub):op,c='add',-b
   elif isinstance(n.op,ast.Mult):op,c='mul',b
   else:return None
   p=shape(n.left,bindings)
  elif a is not None and isinstance(n.op,(ast.Add,ast.Mult)):
   p=shape(n.right,bindings);op,c=('add' if isinstance(n.op,ast.Add) else 'mul'),a
  else:return None
  return None if p is None else p+[(op,c)]
 if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and not n.keywords:
  name=n.func.id
  if name=='abs' and len(n.args)==1:
   p=shape(n.args[0],bindings);return None if p is None else p+[('abs',None)]
  if name not in ('max','min') or len(n.args)!=2:return None
  k=literal(n.args[1]);node=n.args[0]
  if k is None:k=literal(n.args[0]);node=n.args[1]
  if k is None:return None
  p=shape(node,bindings);return None if p is None else p+[(('floor' if name=='max' else 'cap'),k)]
 return None
def grade(case,out,extra):
 text=extra+out['completion']
 text=re.split(r'\n\s*###(?:\s|$)',text,maxsplit=1)[0]
 partial=re.split(r'\n(?=[a-zA-Z_])',text.strip('\n'),maxsplit=1)[0]
 expr=case['sig']+'\n'+partial
 ret=dict(group=case['group'],direction=case['flip'],stop_marker=out['stop_marker'],
          syntax=False,bound_names=False,uses_argument=False,operation_choice=False,
          order=False,literals=False,recognizable_two_step_form=False,behavior=out['verdict'][0]=='pass',unknown_names=[])
 try: tree=ast.parse(expr)
 except SyntaxError:return ret
 ret['syntax']=True
 if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef):return ret
 defs=tree.body[0].body
 arg=case['arg']
 bound={arg,'max','min','abs'}
 usage=set()
 shapes={arg:[]};unknown=set();chain=None
 for st in defs:
  usage.update(n.id for n in ast.walk(st) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load))
  unknown.update(n.id for n in ast.walk(st) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id not in bound)
  if isinstance(st,ast.Assign) and len(st.targets)==1 and isinstance(st.targets[0],ast.Name):
   target=st.targets[0].id
   shapes[target]=shape(st.value,shapes);bound.add(target)
  elif isinstance(st,ast.Return):
   chain=shape(st.value,shapes);break
  else: break
 ret['bound_names']=not unknown
 ret['uses_argument']=arg in usage
 ret['unknown_names']=sorted(unknown)
 # Order and constants are explicit recognizer signals, not semantic-equivalence requirements.
 if chain is not None and len(chain)==2:
  ret['recognizable_two_step_form']=True
  ops=[o for o,_ in chain]; gold=[case['a'],case['b']]
  ret['operation_choice']=sorted(ops)==sorted(gold)
  ret['order']=ops==gold
  ret['literals']=ret['order'] and all(value==expect for (k,value),expect in zip(chain,[case['x'] if gold[0] not in ('abs','neg') else None,case['y'] if gold[1] not in ('abs','neg') else None]))
 return ret
keys=['stop_marker','syntax','bound_names','uses_argument','recognizable_two_step_form','operation_choice','order','literals','behavior']
report={'notes':{'behavior':'unchanged original restricted test passing result; generation with a known function header is not free whole-function authoring',
 'bound_names':'all referenced names are defined by the supplied argument, earlier single-target assignments or allowlisted min/max/abs; separate argument use check',
 'order_and_literals':'recognizer restricted to two supported primitive AST operations; equivalent but different syntax may pass behavior without satisfying these axes',
 'counts':'Independent counts on all attempts, not a weighted success metric. Direct/reversed condition does not alter scoring. Extra prefix is experimental assistance.'},'modes':{}}
detail={}
for mode,extra in [('normal',''),('indent','    '),('scaffold','    result = ')]:
 rows=[grade(a,b,extra) for a,b in zip(legacy,roll[mode])]
 assert [r['group'] for r in legacy]==[r['group'] for r in roll[mode]]
 assert [r['flip'] for r in legacy]==[r['flip'] for r in roll[mode]]
 detail[mode]=rows
 def tally(rs):return {'n':len(rs),**{k:sum(r[k] for r in rs) for k in keys}}
 report['modes'][mode]={'all':tally(rows),'direct':tally([r for r in rows if r['direction']==0]),
  'reverse':tally([r for r in rows if r['direction']==1]),'unknown_names':collections.Counter(n for r in rows for n in r['unknown_names']).most_common(10)}
(out_path:=D/'segmented-summary.json').write_text(json.dumps(report,indent=2)+'\n')
(D/'segmented-detail.json').write_text(json.dumps(detail,indent=2)+'\n')
print(json.dumps(report))
