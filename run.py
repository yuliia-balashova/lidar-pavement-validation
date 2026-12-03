"""Command-line entry point: prepare windows, generate evaluation designs, validate, train and replay."""
from pathlib import Path
import argparse,os,sys,subprocess,json,importlib.util
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
SOFT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
a=sub.add_parser('prepare');a.add_argument('--manifest',required=True);a.add_argument('--output',required=True)
a=sub.add_parser('raw');a.add_argument('--manifest',required=True);a.add_argument('--output',required=True)
a=sub.add_parser('assemble');a.add_argument('--sections-root',required=True);a.add_argument('--output',required=True)
a=sub.add_parser('curve');a.add_argument('--file',required=True);a.add_argument('--section-root',required=True);a.add_argument('--output',required=True)
a=sub.add_parser('import-r6');a.add_argument('--source',required=True);a.add_argument('--output',required=True)
a=sub.add_parser('export');a.add_argument('--dataset',required=True);a.add_argument('--models-root',required=True)
a=sub.add_parser('evaluate');a.add_argument('--predictions',nargs='+',required=True);a.add_argument('--output',required=True);a.add_argument('--dataset')
a=sub.add_parser('train');a.add_argument('--dataset',required=True);a.add_argument('--output',required=True);a.add_argument('--models',nargs='+',choices=['baselines','XGBoost','PointNet2Type','Hybrid'],default=['baselines','XGBoost','PointNet2Type','Hybrid']);a.add_argument('--budget',type=int,choices=[128,512],default=128);a.add_argument('--seed',type=int,default=42,help='Neural-model seed; XGBoost uses dataset config.json primary_seed')
a=sub.add_parser('splits');a.add_argument('--dataset',required=True);a.add_argument('--designs',nargs='+',choices=['loso','random','blocked'],default=['loso','random','blocked']);a.add_argument('--buffers',nargs='+',type=float,default=[0,2,5,10]);a.add_argument('--blocks',type=int,default=5);a.add_argument('--random-seeds',nargs='+',type=int,default=[11,23,37,42,101]);a.add_argument('--infer-section-extents',action='store_true')
a=sub.add_parser('replay');a.add_argument('--dataset',required=True);a.add_argument('--output',required=True);a.add_argument('--models-root')
a=sub.add_parser('validate');a.add_argument('--dataset',required=True)
args=p.parse_args()
if args.command=='curve':
    from preprocessing.curvilinear import run
    print(run(args.file,args.section_root,args.output));raise SystemExit(0)
if args.command=='raw':
    from preprocessing.pipeline import process_manifest
    process_manifest(args.manifest,args.output);raise SystemExit(0)
if args.command=='assemble':
    from preprocessing.pipeline import assemble_sections
    print(assemble_sections(args.sections_root,args.output));raise SystemExit(0)
if args.command=='import-r6':
    from import_frozen import import_r6
    print(import_r6(args.source,args.output));raise SystemExit(0)
if args.command=='export':
    from model_export import export_models
    result=export_models(args.dataset,args.models_root)
    print(json.dumps({k:v for k,v in result.items() if k!='sha256'},indent=2));raise SystemExit(0)
if args.command=='evaluate':
    from evaluate import evaluate
    print(evaluate(args.predictions,args.output,args.dataset).to_string());raise SystemExit(0)
if args.command=='prepare':
    from prepare import prepare
    print(prepare(args.manifest,args.output));raise SystemExit(0)
if args.command=='splits':
    from spatial_splits import create
    from prepare import seal
    print(create(args.dataset,args.designs,args.random_seeds,0.2,args.blocks,args.buffers,infer_section_extents=args.infer_section_extents).to_string());seal(Path(args.dataset));raise SystemExit(0)
if args.command=='replay':
    from replay import replay
    replay(args.dataset,args.output,args.models_root);raise SystemExit(0)
root=Path(args.dataset).resolve();out=Path(getattr(args,'output',root/'validation_output')).resolve()
os.environ['LPV_DATASET_ROOT']=str(root);os.environ['LPV_OUTPUT_ROOT']=str(out)
sys.path.insert(0,str(SOFT/'engine'))
from common import verify_protocol,data
verify_protocol();df,X,Y,features,targets=data()
from validate import validate
validate(root)
if args.command=='validate':print('Dataset validation passed');raise SystemExit(0)
out.mkdir(parents=True,exist_ok=True)
from io_utils import sha256
identity=out/'TRAINING_DATASET.json'
digest=sha256(root/'PROTOCOL_FREEZE.json')
if identity.exists() and json.loads(identity.read_text())['dataset_protocol_sha256']!=digest:
    raise ValueError('Output contains another dataset/split protocol. Use a new output directory.')
identity.write_text(json.dumps({'dataset_protocol_sha256':digest},indent=2)+'\n')
if 'XGBoost' in args.models and importlib.util.find_spec('xgboost') is None:
    raise RuntimeError('Genuine XGBoost is required. Install the tested dependency; no replacement regressor will be used.')
for model in args.models:
    script={'baselines':'baselines.py','XGBoost':'train_xgboost.py'}.get(model,'train_neural.py')
    cmd=[sys.executable,str(SOFT/'engine'/script)]
    if model in ['PointNet2Type','Hybrid']:cmd+=['--model',model,'--budget',str(args.budget),'--seed',str(args.seed)]
    subprocess.run(cmd,cwd=out,check=True,env=os.environ.copy())
from model_export import export_models
result=export_models(root,out)
print('Replay export ready:',result['model_entries'],'fitted entries;',result['prediction_rows'],'prediction rows',flush=True)
