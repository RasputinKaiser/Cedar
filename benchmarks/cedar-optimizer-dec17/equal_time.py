"""Secondary check: spend ~the batched Muon fit time on more AdamW updates."""
from opt_defs import *
limit=json.loads((OUT/'batched-results.json').read_text())['actual_fits'][0]['seconds']
# Calibrate schedule length from earlier AdamW runs, then enforce the wall budget in 8-step batches.
past=json.loads((OUT/'done.json').read_text())
target=int(limit*STEPS/statistics.mean(r['seconds'] for r in past['runs'] if r['arm']=='adamw'))
runs=[]
for seed in SEEDS:
 m,f=model('7M');m.train()
 opt=torch.optim.AdamW(m.parameters(),lr=LR,betas=(.9,.95),weight_decay=WD,fused=True)
 rng=np.random.default_rng(seed);ds=list(MIX)
 i=0;torch.cuda.synchronize();base=time.monotonic()
 while True:
  i+=1
  lr=LR*min(1,i/24)*(.2+.8*.5*(1+math.cos(math.pi*min(i,target)/target)))
  n=ds[int(rng.choice(len(ds),p=list(MIX.values())))];s=rng.integers(0,len(DATA[n])-T-1,B)
  a=torch.as_tensor(np.asarray([DATA[n][k:k+T+1] for k in s],dtype=np.int64),device=DEVICE)
  opt.zero_grad(set_to_none=True)
  loss=F.cross_entropy(forward(f,a[:,:-1]).float().transpose(1,2),a[:,1:])
  loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
  for pg in opt.param_groups:pg['lr']=lr
  opt.step()
  if i%8==0:
   torch.cuda.synchronize();dt=time.monotonic()-base
   if dt>=limit:break
 m.eval();v=stats(f)
 row=dict(seed=seed,steps=i,positions=i*B*T,seconds=dt,mean_bits=statistics.mean(x['bits'] for x in v.values()),metrics=v)
 runs.append(row);print(json.dumps(row),flush=True)
 del m,f,opt;gc.collect();torch.cuda.empty_cache()
(OUT/'equal-time-adam.json').write_text(json.dumps(dict(budget_seconds=limit,schedule_planned_steps=target,runs=runs),indent=2)+'\n')
