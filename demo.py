"""Generate an artificial road surface, prepare overlapping windows and run the model stage.

Each artificial section is a continuous surface sampled on a fixed point grid with a
longitudinally varying transverse depression. Windows of 2 m are taken every 0.5 m,
so neighbouring windows share source points exactly as in a dense mobile-LiDAR survey.
The data are artificial and serve only to test and illustrate the software.
"""
from pathlib import Path
import argparse, json, subprocess, sys, os
import numpy as np, pandas as pd
from prepare import prepare, seal


def demo(output, all_folds=False, sections=5, length=50.0, stride=0.5):
    out = Path(output).resolve(); out.mkdir(parents=True, exist_ok=False)
    src = out / 'synthetic_windows'; src.mkdir()
    rng = np.random.default_rng(2026); rows = []
    for sec in range(sections):
        s_grid = np.arange(0, length + 1e-9, 1 / 6.0); n_grid = np.linspace(-2.975, 2.975, 120)
        S, N = np.meshgrid(s_grid, n_grid, indexing='ij'); S = S.ravel(); N = N.ravel(); ids = np.arange(len(S))
        knots = np.linspace(0, length, 7)
        amp = np.interp(S, knots, rng.uniform(.006, .028, 7)); width = np.interp(S, knots, rng.uniform(.18, .32, 7))
        centre = np.interp(S, knots, rng.uniform(-.2, .6, 7))
        Z = .002 * S + rng.uniform(.004, .012) * N - amp * np.exp(-.5 * ((N - centre) / width) ** 2) + rng.normal(0, .0004, len(S))
        for k, s0 in enumerate(np.arange(0, length - 2 + 1e-9, stride)):
            m = (S >= s0) & (S < s0 + 2)
            name = f'win_{sec:02}_{k:03}.csv'
            pd.DataFrame({'s': S[m] - s0 - 1, 'n': N[m], 'z': Z[m], 'source_point_id': ids[m]}).to_csv(src / name, index=False, float_format='%.17g')
            rows.append({'patch_id': f'S{sec+1:02}W{k+1:03}', 'section': f'S{sec+1:02}', 's_start': float(s0), 'n_center': 0., 'quality_approved': True, 'points_file': name, 'section_s_min':0., 'section_s_max':length})
    pd.DataFrame(rows).to_csv(src / 'manifest.csv', index=False)
    dataset = prepare(src / 'manifest.csv', out / 'dataset')
    sys.path.insert(0, str(Path(__file__).parent))
    from spatial_splits import create
    print(create(dataset).to_string(), flush=True)
    folds = json.loads((dataset / 'splits.json').read_text())
    if not all_folds:
        keep = [f for f in folds if f['split_id'] in ('LOSO_S01', 'Random_42', 'Blocked_b02_0')]
        (dataset / 'splits.json').write_text(json.dumps(keep, indent=1) + '\n'); folds = keep
    seal(dataset)
    env = os.environ.copy(); env.setdefault('OPENBLAS_NUM_THREADS', '2'); env.setdefault('OMP_NUM_THREADS', '2')
    subprocess.run([sys.executable, str(Path(__file__).parent / 'run.py'), 'train', '--dataset', str(dataset), '--output', str(out / 'trained')], check=True, env=env)
    subprocess.run([sys.executable,str(Path(__file__).parent/'run.py'),'replay','--dataset',str(dataset),
                    '--models-root',str(out/'trained'),'--output',str(out/'replayed')],check=True,env=env)
    subprocess.run([sys.executable,str(Path(__file__).parent/'run.py'),'evaluate','--predictions',
                    str(out/'replayed/replayed_predictions.csv'),'--dataset',str(dataset),'--output',str(out/'metrics')],check=True,env=env)
    report = {'data': 'artificial continuous surfaces with overlapping windows', 'windows': len(rows), 'sections': sections,
              'external_splits': [f['split_id'] for f in folds], 'purpose': 'integration test and illustration only'}
    (out / 'DEMO_REPORT.json').write_text(json.dumps(report, indent=2) + '\n'); print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', required=True); p.add_argument('--all-folds', action='store_true')
    a = p.parse_args(); demo(a.output, a.all_folds)
