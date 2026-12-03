"""Fold-safe training of checked NumPy PointNet++-type and Hybrid networks."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np,pandas as pd
from common import HERE,R,data,scale,pack,verify_protocol
from network_numpy import Network,Adam,grouped_inputs
from splits import load
from io_utils import fingerprint, sha256, source_fingerprint
from protocol_config import validate_architecture
CACHE=R/'geometry_cache'
def cache_geometry(budget):
    cfg=json.loads((HERE/'config.json').read_text())['neural'];CACHE.mkdir(parents=True,exist_ok=True)
    dest=CACHE/f'groups_{budget}.npz'
    source=HERE/'inputs'/f'points_{budget}.npz'
    digest=fingerprint({'input':sha256(source), 'groups':cfg['groups'], 'neighbors':cfg['neighbors'],
                        'radius_m':cfg['radius_m'], 'grouping_code':sha256(Path(__file__).with_name('network_numpy.py'))})
    if dest.exists():
        a=np.load(dest)
        if 'cache_fingerprint' in a and str(a['cache_fingerprint'])==digest:
            return a['v'],a['c'],a['coverage']
    points=np.load(source);v,c,coverage=grouped_inputs(points['points'],cfg['groups'],cfg['neighbors'],cfg['radius_m'])
    np.savez_compressed(dest,v=v,c=c,coverage=coverage,cache_fingerprint=digest,patch_id=points['patch_id'])
    pd.DataFrame(dict(patch_id=points['patch_id'],budget=budget,sampled_rows=budget,neighbourhood_row_coverage=coverage)).to_csv(R/f'neighbourhood_coverage_{budget}.csv',index=False)
    return v,c,coverage

def fit_model(v,c,X,Y,train_ids,validation_ids,hybrid,seed,epochs,cfg,select):
    validate_architecture(cfg)
    xm,xs=scale(X,train_ids);ym,ys=scale(Y,train_ids)
    F=((X-xm)/xs).astype('float32');T=((Y-ym)/ys).astype('float32')
    net=Network(hybrid,seed,l2=cfg['L2_weights'])
    opt=Adam(net.params,lr=cfg['learning_rate'],clip=cfg['gradient_clip_norm'],b1=cfg['Adam_beta1'],b2=cfg['Adam_beta2'],eps=cfg['Adam_epsilon'])
    rng=np.random.default_rng(seed);best=np.inf;best_epoch=1;stale=0;curves=[];start=time.time()
    if select and (len(validation_ids)==0 or set(train_ids)&set(validation_ids)):
        raise ValueError('Inner fitting and validation rows must be nonempty and disjoint.')
    for epoch in range(1,epochs+1):
        permutation=rng.permutation(train_ids);total=0.;count=0
        for i in range(0,len(permutation),cfg['batch_size']):
            batch=permutation[i:i+cfg['batch_size']]
            loss,grads=net.loss_grad(v[batch],c[batch],F[batch],T[batch]);opt.step(grads)
            total+=loss*len(batch);count+=len(batch)
        val=np.nan
        if select:
            pred=net.predict(v[validation_ids],c[validation_ids],F[validation_ids])
            val=float(np.mean((pred-T[validation_ids])**2))
            if not np.isfinite(val):raise FloatingPointError('Non-finite validation loss')
            if val<best-cfg['minimum_validation_improvement']:best=val;best_epoch=epoch;stale=0
            else:stale+=1
        curves.append(dict(epoch=epoch,training_objective=total/count,validation_MSE=val,elapsed_s=time.time()-start))
        if select and epoch>=cfg['minimum_epochs_before_stopping'] and stale>=cfg['patience']:break
    return net,(xm,xs,ym,ys),best_epoch if select else epochs,curves

def run(model,budget,seed,only_loso=False):
    verify_protocol()
    cfgall=json.loads((HERE/'config.json').read_text());cfg=cfgall['neural']
    df,X,Y,features,targets=data();v,c,_=cache_geometry(budget)
    if len(v)!=len(df):
        raise ValueError('Cached point groups and input windows have different lengths.')
    hybrid=model=='Hybrid'
    root=R/'neural'/f'{model}_p{budget}_seed{seed}';root.mkdir(parents=True,exist_ok=True)
    protocol=hashlib.sha256((HERE/'PROTOCOL_FREEZE.json').read_bytes()).hexdigest()
    code=source_fingerprint([Path(__file__), *[Path(__file__).with_name(n) for n in
                            ('network_numpy.py','common.py','splits.py')], Path(__file__).parents[1]/'io_utils.py',
                            Path(__file__).parents[1]/'protocol_config.py'])
    (root/'run.json').write_text(json.dumps(dict(model=model,implementation='checked explicit NumPy reverse pass',budget=budget,seed=seed,protocol_sha256=protocol,training_code_sha256=code,architecture=cfg),indent=2))
    for fold in load():
        if only_loso and fold['scheme']!='LOSO':continue
        out=root/fold['split_id'];out.mkdir(exist_ok=True)
        if (out/'training.json').exists() and (out/'predictions.csv').exists() and (out/'weights.npz').exists():
            previous=json.loads((out/'training.json').read_text())
            if previous['protocol_sha256']==protocol and previous['training_code_sha256']==code and (out/'scalers.npz').exists():
                print('Resume skip',model,budget,seed,fold['split_id'],flush=True);continue
        tr=np.asarray(fold['train']);te=np.asarray(fold['test']);fit=np.asarray(fold['inner_fit']);va=np.asarray(fold['inner_validation']);t0=time.time()
        _,_,chosen,innercurve=fit_model(v,c,X,Y,fit,va,hybrid,seed,cfg['max_epochs'],cfg,True)
        net,scalers,_,outercurve=fit_model(v,c,X,Y,tr,None,hybrid,seed,chosen,cfg,False)
        xm,xs,ym,ys=scalers;F=((X[te]-xm)/xs).astype('float32')
        pred=net.predict(v[te],c[te],F)*ys+ym
        pack(df,te,pred,fold,model,budget,seed).to_csv(out/'predictions.csv',index=False)
        net.save(out/'weights.npz');np.savez_compressed(out/'scalers.npz',x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys)
        curves=pd.concat([pd.DataFrame(innercurve).assign(stage='inner_selection'),pd.DataFrame(outercurve).assign(stage='outer_refit')],ignore_index=True);curves.to_csv(out/'learning_curves.csv',index=False)
        record=dict(split_id=fold['split_id'],scheme=fold['scheme'],fold=fold['fold'],model=model,point_budget=budget,seed=seed,inner_section=fold['inner_section'],selected_epochs=chosen,inner_epochs_executed=len(innercurve),n_outer_train=len(tr),n_outer_test=len(te),parameter_count=sum(p.size for p in net.params.values()),seconds=time.time()-t0,protocol_sha256=protocol,training_code_sha256=code)
        (out/'training.json').write_text(json.dumps(record,indent=2))
        print('Neural',model,'p',budget,'seed',seed,fold['split_id'],'epochs',chosen,'seconds',round(time.time()-t0,1),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['PointNet2Type','Hybrid']);ap.add_argument('--budget',type=int,choices=[128,512],default=128);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--loso-only',action='store_true');ap.add_argument('--extras',action='store_true');args=ap.parse_args()
    if args.extras:
        for budget in [128,512]:
            for seed in [11,23,42]:
                if budget==128 and seed==42:continue
                for model in ['PointNet2Type','Hybrid']:run(model,budget,seed,True)
    elif args.model:run(args.model,args.budget,args.seed,args.loso_only)
    else:raise ValueError('Specify --model or --extras')
if __name__=='__main__':main()
