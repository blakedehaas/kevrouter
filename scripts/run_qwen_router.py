#!/usr/bin/env python3
"""Qwen 3.5 next-token router, trained with LoRA and benchmark soft targets."""
import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(os.environ['QWEN_PROJECT_ROOT']); DATA=ROOT/'data/experiments/kev_4b_9b_v3'
REVISIONS={'0.8b':('0.8B','dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68'),'4b':('4B','1001bb4d826a52d1f399e183466143f4da7b741b'),'9b':('9B','68c46c4b3498877f3ef123c856ecfde50c39f404')}
COSTS={'deepseek-v3-0324':.002,'gpt-5-chat':.0022,'deepseek-v3.1-terminus':.0038,'qwen3-235b-a22b-2507':.0071,'intern-s1':.0095,'kimi-k2-0905':.0125,'claude-sonnet-4':.0158,'gemini-2.5-flash':.0195,'qwen3-235b-a22b-thinking-2507':.021,'deepseek-r1-0528':.0485,'glm-4.6':.054,'gpt-5':.152,'gemini-2.5-pro':.245}
TARGETS=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','in_proj_qkv','in_proj_z','in_proj_a','in_proj_b','out_proj']

def read(path):
    with path.open() as f:return [json.loads(x) for x in f if x.strip()]
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def verify():
    manifest=json.loads((DATA/'manifest.json').read_text())
    for k,v in manifest['splits'].items():
        assert sha(DATA/f'{k}.jsonl')==v['sha256'],k
    expected=json.loads((Path(os.environ['QWEN_RUN_ROOT'])/'code/input_hashes.json').read_text())
    for p,h in expected.items():
        assert sha(ROOT/p)==h,p
    return manifest

def target(row,names):
    t=row['questions']['destination']['target']; v=np.array([t.get(n,0.) for n in names],dtype=np.float64)
    if not np.isfinite(v).all() or (v<0).any() or v.sum()<=0:raise ValueError('Invalid target')
    return v/v.sum()

def encode(row,tok,names,descriptions,max_state):
    # Keep the recorded query text only; do not include benchmark labels or outcomes.
    state=tok.encode(row['state'],add_special_tokens=False)[:max_state]
    prefix=tok.encode('Choose the best destination for the request. Select the model that answers correctly at the lowest cost.\n\nRequest:\n',add_special_tokens=False)
    suffix='\n\nAvailable models:\n'+'\n'.join(f'{chr(65+i)}: {descriptions[n]}' for i,n in enumerate(names))+'\n\nThe best destination is:'
    return prefix+state+tok.encode(suffix,add_special_tokens=False)

def predict(model,ids,token_ids,device):
    x=torch.tensor([ids],dtype=torch.long,device=device)
    return model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1,token_ids].float()

def train(model,tok,names,descriptions,token_ids,device,out,pilot):
    records=read(DATA/('pilot_train.jsonl' if pilot else 'train.jsonl'))
    seed=42;random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=2e-4,weight_decay=.01)
    epochs=3;accum=8;total=5 if pilot else epochs*((len(records)+accum-1)//accum)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=2e-4,total_steps=total,pct_start=.1 if total>10 else .4)
    model.train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});opt.zero_grad(set_to_none=True)
    start=time.monotonic();steps=0;seen=0
    for ep in range(epochs):
        order=list(range(len(records)));random.shuffle(order)
        for offset in range(0,len(order),accum):
            batch=order[offset:offset+accum]
            for idx in batch:
                row=records[idx];ids=encode(row,tok,names,descriptions,1023)
                z=predict(model,ids,token_ids,device);t=torch.tensor(target(row,names),device=device,dtype=torch.float32)
                loss=-(t*torch.log_softmax(z,dim=-1)).sum();(loss/len(batch)).backward();seen+=1
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0,error_if_nonfinite=True)
            opt.step();scheduler.step();opt.zero_grad(set_to_none=True);steps+=1
            if steps==1 or steps%10==0:print(f'epoch={ep+1} step={steps}/{total} seen={seen} loss={loss.item():.4f} elapsed={time.monotonic()-start:.1f}s',flush=True)
            if pilot and steps==total:break
        if pilot and steps==total:break
    elapsed=time.monotonic()-start
    if not pilot and (seen!=len(records)*epochs or steps!=total):raise RuntimeError('Incomplete training')
    model.save_pretrained(out/'checkpoint',safe_serialization=True)
    stats={'records_seen':seen,'training_records':len(records),'epochs':epochs,'steps':steps,'lr':2e-4,'lora_rank':16,'lora_alpha':32,'train_seconds':elapsed,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'pilot_projected_hours':elapsed/steps*(3*((9193+7)//8))/3600 if pilot else None}
    (out/'training_metrics.json').write_text(json.dumps(stats,indent=2)+'\n');print('training:',stats,flush=True)
    if pilot and stats['pilot_projected_hours']>64:raise RuntimeError('Pilot projects >64h training; full jobs blocked')

def main():
    p=argparse.ArgumentParser();p.add_argument('--size',choices=REVISIONS,required=True);p.add_argument('--variant',choices=['pilot','base','finetuned'],required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=False);manifest=verify();torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    upper,rev=REVISIONS[a.size];model_id=f'Qwen/Qwen3.5-{upper}-Base';tok=AutoTokenizer.from_pretrained(model_id,revision=rev,local_files_only=True)
    samples=read(DATA/'train.jsonl'); q=samples[0]['questions']['destination'];names=list(q['criteria']);descriptions=q['criteria']
    if len(names)!=13 or set(names)!=set(COSTS):raise ValueError('Unexpected candidate universe')
    token_ids=[]
    for i in range(13):
        t=tok.encode(' '+chr(65+i),add_special_tokens=False)
        if len(t)!=1:raise ValueError(f'Class label is not one token: {t}')
        token_ids.append(t[0])
    if len(set(token_ids))!=13:raise ValueError('Repeated class token')
    meta={'size':a.size,'variant':a.variant,'base_model':model_id,'revision':rev,'model_names':names,'label_token_ids':token_ids,'train_state_token_limit':1023,'eval_state_token_limit':2047,'training_data':manifest['splits']['train'],'parameterization':'Qwen next-token label logits; no Kev pointer head','gpu':torch.cuda.get_device_name(0),'seed':42,'torch':torch.__version__}
    (a.output_dir/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=rev,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    if a.variant in ['pilot','finetuned']:
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,lora_dropout=.05,target_modules=TARGETS))
        model.print_trainable_parameters();train(model,tok,names,descriptions,token_ids,'cuda',a.output_dir,a.variant=='pilot')
    model.eval()
    def run_logits(records,split):
        results=[]
        with torch.inference_mode():
            for i,row in enumerate(records):
                start=time.perf_counter();ids=encode(row,tok,names,descriptions,2047);torch.cuda.synchronize();t=time.perf_counter()
                z=predict(model,ids,token_ids,'cuda');torch.cuda.synchronize();forward=(time.perf_counter()-t)*1000;elapsed=(time.perf_counter()-start)*1000
                results.append((z.cpu().numpy(),forward,elapsed))
                if (i+1)%100==0:print(f'{split} {i+1}/{len(records)}',flush=True)
        return results
    temp=1.
    if a.variant in ['pilot','finetuned']:
        cal=read(DATA/'calibration.jsonl');cal=cal[:8] if a.variant=='pilot' else cal
        lr=run_logits(cal,'calibration');z=np.array([v[0] for v in lr]);t=np.array([target(r,names) for r in cal])
        fit=minimize_scalar(lambda logt:float(np.mean(logsumexp(z/np.exp(logt),axis=1)-np.sum(t*z/np.exp(logt),axis=1))),bounds=(-5,5),method='bounded')
        if not fit.success or not np.isfinite(fit.fun):raise RuntimeError('Temperature fit failed')
        temp=float(np.exp(fit.x)); (a.output_dir/'checkpoint'/'router_config.json').write_text(json.dumps({'temperature':temp,'model_names':names,'label_token_ids':token_ids,'revision':rev},indent=2)+'\n')
    meta['temperature']=temp;(a.output_dir/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for split in ['development','test_id','test_ood']:
        records=read(DATA/f'{split}.jsonl');records=records[:8] if a.variant=='pilot' else records
        raw=read(ROOT/'data/processed'/f"{'val' if split=='development' else split}.jsonl");res=run_logits(records,split);metrics={k:{'total':0,'correct':0,'cost':0.,'optimal':0} for k in ['argmax','cost_utility_mu_2.5','paper_tier_gate_tau_0.6']};bench={};saved=[]
        for row,(z,forward,elapsed) in zip(records,res):
            md=row['_meta'];source=raw[md['processed_row']]
            if (source['query_hash'],source['dataset'],source['index'])!=(md['query_hash'],md['dataset'],md['index']):raise ValueError('Data mismatch')
            avail=source['model_evals'];idx=[i for i,n in enumerate(names) if n in avail];v=z[idx]/temp;pr=np.exp(v-logsumexp(v));prob={names[i]:float(p) for i,p in zip(idx,pr)}
            chosen=max(prob,key=prob.get);utility=max(prob,key=lambda n:prob[n]-2.5*COSTS[n]);cheap=[n for n in prob if COSTS[n]<=.01];flag=[n for n in prob if COSTS[n]>.01];c=max(cheap,key=prob.get) if cheap else None;gate=c if c is not None and (prob[c]>=.6 or not flag) else max(flag,key=prob.get)
            entry={'dataset':source['dataset'],'index':source['index'],'processed_row':md['processed_row'],'eligible_probabilities':prob,'logits':dict(zip(names,map(float,z))),'temperature':temp,'forward_ms':forward,'predictor_call_ms':elapsed,'policies':{}}
            for pol,name in [('argmax',chosen),('cost_utility_mu_2.5',utility),('paper_tier_gate_tau_0.6',gate)]:
                ev=avail[name];correct=float(ev['score'])>=1;cost=float(ev['cost']);optimal=correct and name==source['optimal_model'];m=metrics[pol];m['total']+=1;m['correct']+=correct;m['cost']+=cost;m['optimal']+=optimal
                entry['policies'][pol]={'chosen':name,'correct':correct,'cost':cost,'optimal':optimal}
                if pol=='argmax':
                    b=bench.setdefault(source['dataset'],{'total':0,'correct':0,'cost':0.});b['total']+=1;b['correct']+=correct;b['cost']+=cost
            saved.append(entry)
        summary={k:{'total_queries':m['total'],'routing_accuracy':100*m['correct']/m['total'],'optimal_match_rate':100*m['optimal']/m['total'],'avg_cost_per_query_usd':m['cost']/m['total'],'cost_per_correct_usd':m['cost']/m['correct'] if m['correct'] else None} for k,m in metrics.items()}
        result={'policies':summary,'argmax_by_benchmark':bench,'latency':{'mean_forward_ms':float(np.mean([x[1] for x in res])),'mean_predictor_call_ms':float(np.mean([x[2] for x in res]))}}
        with (a.output_dir/f'{split}_predictions.jsonl').open('x') as f:
            for x in saved:f.write(json.dumps(x,allow_nan=False)+'\n')
        (a.output_dir/f'{split}_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(split,summary['argmax'],flush=True)
    (a.output_dir/'COMPLETE').write_text('ok\n')
if __name__=='__main__':main()
