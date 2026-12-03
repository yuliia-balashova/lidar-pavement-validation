"""Actual XGBoost runner. Never substitutes another package under this name."""
import importlib.util,json,time
import numpy as np,pandas as pd
from common import HERE,R,data,scale,pack,verify_protocol
from splits import load
def main():
    verify_protocol();cfgall=json.loads((HERE/'config.json').read_text());cfg=cfgall['xgboost'];seed=int(cfgall['primary_seed'])
    if importlib.util.find_spec('xgboost') is None:
        status=dict(model='XGBoost',status='not_run_missing_genuine_package',planned_outer_splits=len(load()),predictions_created=False,replacement_model_used=False)
        (R/'XGBoost_status.json').write_text(json.dumps(status,indent=2))
        raise RuntimeError('Install genuine XGBoost before training; no substitute is used.')
    import xgboost as xgb
    df,X,Y,features,targets=data();root=R/'xgboost';root.mkdir(exist_ok=True)
    allpred=[];tune=[];training=[]
    base=dict(objective=cfg['objective'],tree_method=cfg['tree_method'],subsample=cfg['subsample'],colsample_bytree=cfg['colsample_bytree'],min_child_weight=cfg['min_child_weight'],nthread=cfg['nthread'],seed=seed,eval_metric='rmse')
    for fold in load():
        out=root/fold['split_id'];out.mkdir(exist_ok=True)
        tr=np.array(fold['train']);te=np.array(fold['test']);fit=np.array(fold['inner_fit']);va=np.array(fold['inner_validation'])
        xm,xs=scale(X,fit);ym,ys=scale(Y,fit);x=((X-xm)/xs).astype('float32');y=((Y-ym)/ys).astype('float32')
        candidate_loss=[];rounds=[]
        for k,params in enumerate(cfg['candidates']):
            losses=[];counts=[]
            for j,target in enumerate(targets):
                a=xgb.DMatrix(x[fit],label=y[fit,j],feature_names=features);b=xgb.DMatrix(x[va],label=y[va,j],feature_names=features)
                model=xgb.train({**base,**params},a,num_boost_round=cfg['max_rounds'],evals=[(b,'inner_validation')],early_stopping_rounds=cfg['early_stopping_rounds'],verbose_eval=False)
                count=int(model.best_iteration)+1;p=model.predict(b,iteration_range=(0,count))
                losses.append(float(np.mean((p-y[va,j])**2)));counts.append(count)
                tune.append(dict(split_id=fold['split_id'],candidate=k,target=target,validation_standardised_MSE=losses[-1],selected_rounds=count))
            candidate_loss.append(float(np.mean(losses)));rounds.append(counts)
        chosen=int(np.argmin(candidate_loss));counts=rounds[chosen]
        xm,xs=scale(X,tr);ym,ys=scale(Y,tr);x=((X-xm)/xs).astype('float32');y=((Y-ym)/ys).astype('float32')
        p=np.empty((len(te),4))
        for j,target in enumerate(targets):
            a=xgb.DMatrix(x[tr],label=y[tr,j],feature_names=features);b=xgb.DMatrix(x[te],feature_names=features)
            model=xgb.train({**base,**cfg['candidates'][chosen]},a,num_boost_round=counts[j],verbose_eval=False)
            p[:,j]=model.predict(b)*ys[j]+ym[j];model.save_model(out/f'{target}.json')
        np.savez_compressed(out/'scalers.npz',x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys)
        pred=pack(df,te,p,fold,'XGBoost',seed=seed);pred.to_csv(out/'predictions.csv',index=False);allpred.append(pred)
        training.append(dict(split_id=fold['split_id'],seed=seed,chosen_candidate=chosen,rounds=counts,inner_section=fold['inner_section']))
        print('Actual XGBoost',fold['split_id'],chosen,counts,flush=True)
    pd.concat(allpred,ignore_index=True).to_csv(root/'predictions.csv',index=False);pd.DataFrame(tune).to_csv(root/'tuning.csv',index=False);(root/'training.json').write_text(json.dumps(training,indent=2))
    (R/'XGBoost_status.json').write_text(json.dumps(dict(model='XGBoost',seed=seed,status='completed',version=xgb.__version__,outer_splits=len(load()),predictions_created=True,replacement_model_used=False),indent=2))
if __name__=='__main__':main()
