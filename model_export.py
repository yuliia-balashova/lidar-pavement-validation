"""Build a portable replay catalogue from completed training outputs."""
from pathlib import Path
import json
import pandas as pd
from io_utils import read_csv, sha256


def export_models(dataset, models_root):
    dataset, root = Path(dataset).resolve(), Path(models_root).resolve()
    folds = {f['split_id']: f for f in json.loads((dataset/'splits.json').read_text())}
    catalogue, frames, hashes = [], [], {}

    def register(kind, model, budget, seed, split, path, files):
        if split not in folds:
            raise ValueError('Output includes a split absent from this dataset: '+split)
        for p in files:
            if not p.is_file():
                raise ValueError('Incomplete fitted model: '+str(p))
            hashes[str(p.relative_to(root))] = sha256(p)
        catalogue.append(dict(kind=kind, model=model, budget=int(budget), seed=int(seed),
                              split_id=split, path=str(path.relative_to(root))))

    baseline = root/'baselines/predictions.csv'
    if baseline.exists():
        frame = read_csv(baseline, low_memory=False)
        frames.append(frame)
        for split, group in frame[frame.model=='RidgeTuned'].groupby('split_id'):
            p = root/'baselines/models'/f'{split}_Ridge.npz'
            register('ridge','RidgeTuned',0,42,split,p,[p])
    for prediction in sorted((root/'xgboost').glob('*/predictions.csv')):
        frame = read_csv(prediction, low_memory=False); frames.append(frame)
        seed = int(json.loads((dataset/'config.json').read_text())['primary_seed'])
        if 'seed' not in frame or frame['seed'].isna().any() or not (frame['seed']==seed).all():
            raise ValueError('XGBoost prediction seed does not match the dataset primary_seed.')
        split = prediction.parent.name
        files = [prediction.parent/'scalers.npz'] + [prediction.parent/(t+'.json') for t in ('Dmean','RD','RA','RW')]
        register('xgboost','XGBoost',0,seed,split,prediction.parent,files)
    for prediction in sorted((root/'neural').glob('*/*/predictions.csv')):
        frame = read_csv(prediction, low_memory=False); frames.append(frame)
        info = json.loads((prediction.parent/'training.json').read_text())
        register('neural',info['model'],info['point_budget'],info['seed'],info['split_id'],prediction.parent,
                 [prediction.parent/n for n in ('weights.npz','scalers.npz','training.json')])
    if not frames:
        raise ValueError('No completed training predictions found.')
    expected = pd.concat(frames, ignore_index=True)
    keys = ['model','point_budget','seed','split_id','patch_id']
    if expected[keys].isna().any().any() or expected.duplicated(keys).any():
        raise ValueError('Missing or duplicate prediction identities.')
    if set(expected.split_id)-set(folds):
        raise ValueError('Predictions contain unknown splits.')
    expected.to_csv(root/'expected_predictions.csv',index=False,float_format='%.17g')
    (root/'model_catalog.json').write_text(json.dumps(catalogue,indent=2)+'\n')
    for name in ('expected_predictions.csv','model_catalog.json'):
        hashes[name] = sha256(root/name)
    meta = dict(format_version=2, dataset_protocol_sha256=sha256(dataset/'PROTOCOL_FREEZE.json'),
                model_entries=len(catalogue), prediction_rows=len(expected), sha256=hashes)
    (root/'REPLAY_MANIFEST.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta
