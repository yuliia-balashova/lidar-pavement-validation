"""Real fold-fitted constants/Ridge and direct geometric reference comparators."""
import json,time
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from common import HERE,R,data,scale,pack,verify_protocol
from protocol_config import validate_geometry
from splits import load
from reference_geometry import bin_stats,detrend,target_from_detrended
def references(df,targets):
    cfg=json.loads((HERE/'inputs/geometry_config.json').read_text());out={};statuses=[]
    validate_geometry(cfg)
    profiles=np.load(HERE/'inputs/profiles_all.npz');lookup={v:i for i,v in enumerate(profiles['patch_id'])}
    full=[]
    for pid in df.patch_id:
        result=target_from_detrended(detrend(profiles['raw'][lookup[pid]],cfg),cfg)
        if result is None:
            raise ValueError('A frozen full profile has no accepted component: '+str(pid))
        full.append([result[t] for t in targets])
    full=np.array(full)
    if not np.allclose(full,df[targets].to_numpy(),atol=1e-12,rtol=1e-10):
        raise ValueError('Full-profile targets differ from the frozen table.')
    out[('DirectGeometryFull',0)]=full
    for budget in [128,512]:
        cloud=np.load(HERE/'inputs'/f'points_{budget}.npz')
        if not np.array_equal(cloud['patch_id'],df.patch_id.to_numpy(dtype=str)):
            raise ValueError('Sampled-point and window identities differ.')
        rows=[]
        for i,p in enumerate(cloud['points']):
            n=p[:,1]*4;z=p[:,2]*.1
            q,c=bin_stats(n,z,np.linspace(-2,2,41));valid=c>0;reason='insufficient_profile_support'
            pred=np.full(4,np.nan)
            if valid.mean()>=.95:
                profile=np.interp(np.arange(40),np.flatnonzero(valid),q[valid,1])
                result=target_from_detrended(detrend(profile,cfg),cfg)
                reason='no_accepted_component'
                if result is not None and not result['boundary'] and .25<=result['RW']<=2.5:
                    pred=np.array([result[t] for t in targets]);reason='valid'
            rows.append(pred);statuses.append(dict(patch_id=df.iloc[i].patch_id,section=df.iloc[i].section,point_budget=budget,profile_valid_fraction=float(valid.mean()),status=reason))
        out[('DirectGeometrySampled',budget)]=np.array(rows)
    pd.DataFrame(statuses).to_csv(R/'direct_geometry_coverage.csv',index=False)
    rows=[]
    for (name,budget),p in out.items():
        for i in range(len(df)):rows.append(dict(patch_id=df.iloc[i].patch_id,section=df.iloc[i].section,model=name,point_budget=budget,**{t+'_pred':p[i,j] for j,t in enumerate(targets)}))
    pd.DataFrame(rows).to_csv(R/'direct_geometry_predictions_once.csv',index=False)
    return out
def main():
    verify_protocol();cfg=json.loads((HERE/'config.json').read_text());df,X,Y,features,targets=data()
    # Use float64 physical units for metrics and model fitting; no target quantisation.
    X=df[features].to_numpy(float);Y=df[targets].to_numpy(float)
    out=R/'baselines';out.mkdir(exist_ok=True);(out/'models').mkdir(exist_ok=True)
    direct=references(df,targets);allpred=[];tuning=[];training=[];t0=time.time()
    for fold in load():
        tr=np.array(fold['train']);te=np.array(fold['test']);fit=np.array(fold['inner_fit']);va=np.array(fold['inner_validation'])
        for name,p in [('TrainingMean',np.tile(Y[tr].mean(0),(len(te),1))),('TrainingMedian',np.tile(np.median(Y[tr],axis=0),(len(te),1)))]:
            allpred.append(pack(df,te,p,fold,name))
        xm,xs=scale(X,fit);ym,ys=scale(Y,fit);x=(X-xm)/xs;y=(Y-ym)/ys
        losses=[]
        for alpha in cfg['ridge_alphas']:
            model=Ridge(alpha=alpha).fit(x[fit],y[fit]);p=model.predict(x[va]);loss=float(np.mean((p-y[va])**2));losses.append(loss)
            tuning.append(dict(split_id=fold['split_id'],alpha=alpha,validation_MSE=loss,inner_section=fold['inner_section']))
        alpha=cfg['ridge_alphas'][int(np.argmin(losses))]
        xm,xs=scale(X,tr);ym,ys=scale(Y,tr);model=Ridge(alpha=alpha).fit((X[tr]-xm)/xs,(Y[tr]-ym)/ys)
        p=model.predict((X[te]-xm)/xs)*ys+ym;allpred.append(pack(df,te,p,fold,'RidgeTuned'))
        np.savez_compressed(out/'models'/f'{fold["split_id"]}_Ridge.npz',x_mean=xm,x_scale=xs,y_mean=ym,y_scale=ys,coef=model.coef_,intercept=model.intercept_,alpha=alpha)
        training.append(dict(split_id=fold['split_id'],model='RidgeTuned',alpha=alpha,inner_section=fold['inner_section'],n_train=len(tr),n_test=len(te)))
        for (name,budget),p in direct.items():allpred.append(pack(df,te,p[te],fold,name,budget))
        pd.concat(allpred,ignore_index=True).to_csv(out/'predictions.csv',index=False)
        print('Baseline',fold['split_id'],'alpha',alpha,'seconds',round(time.time()-t0,1),flush=True)
    pd.DataFrame(tuning).to_csv(out/'tuning.csv',index=False);pd.DataFrame(training).to_csv(out/'training_log.csv',index=False)
if __name__=='__main__':main()
