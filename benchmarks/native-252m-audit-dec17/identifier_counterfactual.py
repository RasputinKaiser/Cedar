"""Test one bounded counterfactual; never execute generated Python."""
import ast, json, operator, re
from collections import Counter
from pathlib import Path

OPS={ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul}
CALLS={"abs":(abs,1),"min":(min,2),"max":(max,2)}

def diagnostic(header, body, samples, expected):
    """Return raw/assisted behavior; repair only one distinct free value name."""
    try:
        if len(header)+len(body)>2048:
            raise ValueError
        tree=ast.parse(header+"\n"+body)
        if len(tree.body)!=1 or len(list(ast.walk(tree)))>160:
            raise ValueError
        fn,=tree.body
        if type(fn) is not ast.FunctionDef or fn.decorator_list or fn.returns or fn.type_comment:
            raise ValueError
        args=fn.args
        if (args.posonlyargs or len(args.args)!=1 or args.defaults or args.vararg
            or args.kwonlyargs or args.kwarg or args.args[0].annotation):
            raise ValueError
        arg=args.args[0].arg
        if arg in CALLS or not 1<=len(fn.body)<=5:
            raise ValueError
        bound={arg}
        assigned=set()
        unknown=set()
        used=set()
        def check(x):
            if isinstance(x,ast.Constant) and type(x.value) is int and abs(x.value)<=10000:
                return
            if isinstance(x,ast.Name) and x.id not in CALLS:
                used.add(x.id)
                if x.id not in bound:
                    unknown.add(x.id)
                return
            if isinstance(x,ast.BinOp) and type(x.op) in OPS:
                check(x.left);check(x.right);return
            if isinstance(x,ast.UnaryOp) and type(x.op) in (ast.UAdd,ast.USub):
                check(x.operand);return
            if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id in CALLS and not x.keywords:
                if len(x.args)!=CALLS[x.func.id][1]:
                    raise ValueError
                for a in x.args:
                    check(a)
                return
            raise ValueError
        for i,s in enumerate(fn.body):
            if i==len(fn.body)-1:
                if not isinstance(s,ast.Return):
                    raise ValueError
                check(s.value)
            else:
                if not isinstance(s,ast.Assign) or s.type_comment or len(s.targets)!=1 or not isinstance(s.targets[0],ast.Name):
                    raise ValueError
                name=s.targets[0].id
                if name in CALLS or name in bound:
                    raise ValueError
                check(s.value);bound.add(name);assigned.add(name)
    except (ValueError,SyntaxError,RecursionError):
        return "outside_grammar",False,False

    def evaluate(v, alias):
        scope={arg:v}
        if alias is not None:
            scope[alias]=v
        def expr(x):
            if isinstance(x,ast.Constant):return x.value
            if isinstance(x,ast.Name):return scope[x.id]
            if isinstance(x,ast.BinOp):return OPS[type(x.op)](expr(x.left),expr(x.right))
            if isinstance(x,ast.UnaryOp):return -expr(x.operand) if type(x.op) is ast.USub else expr(x.operand)
            return CALLS[x.func.id][0](*(expr(a) for a in x.args))
        for s in fn.body[:-1]:
            scope[s.targets[0].id]=expr(s.value)
        return expr(fn.body[-1].value)
    if not unknown:
        ok=all(evaluate(x,None)==y for x,y in zip(samples,expected))
        return "already_bound",ok,ok
    if len(unknown)!=1 or arg in used or unknown & assigned:
        return "ambiguous_binding",False,False
    alias=next(iter(unknown))
    ok=all(evaluate(x,alias)==y for x,y in zip(samples,expected))
    return "one_alias",False,ok

def controls():
    h="def f(parcel):"
    ins=[-4,0,23]; out=[v*3+1 for v in ins]
    cases=[
       ("    return parcel * 3 + 1", ("already_bound",True,True)),
       ("    return score * 3 + 1", ("one_alias",False,True)),
       ("    return score * 3 + 2", ("one_alias",False,False)),
       ("    j = score * 3\n    return j + 1", ("one_alias",False,True)),
       ("    return score * 3 + total", ("ambiguous_binding",False,False)),
       ("    return parcel + score", ("ambiguous_binding",False,False)),
       ("    j = score\n    score = j + 2\n    return score", ("ambiguous_binding",False,False)),
       ("    return max(score, ceiling)", ("ambiguous_binding",False,False)),
       ("    return score.real", ("outside_grammar",False,False)),
       ("    return abs(x=score)", ("outside_grammar",False,False)),
       ("    return score ** 8", ("outside_grammar",False,False)),
       ("    return {score: 7}", ("outside_grammar",False,False)),
    ]
    for b,want in cases:
        assert diagnostic(h,b,ins,out)==want, b
    return len(cases)

OP={"add":operator.add,"mul":operator.mul,"floor":max,"cap":min,
    "abs":lambda v,_:abs(v),"neg":lambda v,_:-v}

def score(cases,rows,extra):
    assert len(cases)==len(rows)
    assert len(cases)>0
    groups={}
    counts={k:Counter() for k in ("all","direct","reverse")}
    grid=list(range(-20,21))+[27,-28]
    for c,r in zip(cases,rows):
        assert (c["group"],c["flip"])==(r["group"],r["flip"])
        body=re.split(r"\n\s*###(?:\s|$)",extra+r["completion"],maxsplit=1)[0]
        body=re.split(r"\n(?=[a-zA-Z_])",body.strip("\n"),maxsplit=1)[0]
        gold=[OP[c["b"]](OP[c["a"]](v,c["x"]),c["y"]) for v in grid]
        why,raw,assisted=diagnostic(c["sig"],body,grid,gold)
        k="reverse" if c["flip"] else "direct"
        for axis in ("all",k):
            t=counts[axis]
            t["n"]+=1
            t[why]+=1
            t["raw"]+=raw
            t["assisted"]+=assisted
            t["repair_only_pass"]+=assisted and not raw
            t["original_judge_pass"]+=r["verdict"][0]=="pass"
        g=groups.setdefault(c["group"],{})
        assert k not in g
        g[k]=(raw,assisted)
    paired={"n":len(groups)}
    for i,label in enumerate(("raw","assisted")):
        paired[label]=sum(g["direct"][i] and g["reverse"][i] for g in groups.values())
    return {**{k:dict(v) for k,v in counts.items()},"both_directions":paired}

def main():
    d=Path(__file__).resolve().parent
    cases=json.loads((d.parent/"native-252m-order-dec17"/"composed-familiar-format-raw.json").read_text())
    roll=json.loads((d/"prefix-rollout.json").read_text())
    report={"controls":controls(),"scope":"Prior familiar-format 252M generations; known header; no re-decoding or weight changes.",
            "modes":{k:score(cases,roll[k],x) for k,x in (("normal",""),("scaffold","    result = "))}}
    (d/"identifier-counterfactual.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
if __name__=="__main__":
    main()

