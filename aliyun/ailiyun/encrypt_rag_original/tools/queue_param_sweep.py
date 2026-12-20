#!/usr/bin/env python3
"""Queue D1-D3 parameter sweeps on NQ 30k using run_fixed_eval.py (offline).

Grids (matching 实验执行清单 D1-D3):
  d1: N (top_k_coarse) in {1,2,3,4,5,6,7}
  d2: max_cluster_size in {3000,5000,7000}
  d3: b (branching_factor) in {1,2,5,10} x D (tree_depth) in {1..6}
Example (small 47-query overnight run):
  python tools/queue_param_sweep.py --grid all --limit 47 --out-root ../experiment_prep/fixed_runs/param_sweep_47q
"""
import argparse, csv, json, os, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EVAL = os.path.join(ROOT, 'tools', 'run_fixed_eval.py')


def configs(grid):
    if grid == 'd1':
        return [('d1', {'coarse': n}, f'd1_N{n}') for n in range(1, 8)]
    if grid == 'd2':
        return [('d2', {'max_cluster_size': s}, f'd2_s{s}') for s in (3000, 5000, 7000)]
    if grid == 'd3':
        out = []
        for b in (1, 2, 5, 10):
            for D in range(1, 7):
                out.append(('d3', {'branch': b, 'depth': D}, f'd3_b{b}_D{D}'))
        return out
    if grid == 'all':
        return configs('d1') + configs('d2') + configs('d3')
    raise ValueError(grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', choices=['d1', 'd2', 'd3', 'all'], default='all')
    ap.add_argument('--limit', type=int, default=47, help='queries to evaluate (47/100/500)')
    ap.add_argument('--out-root', default=os.path.join(ROOT, '..', 'experiment_prep', 'fixed_runs', 'param_sweep'))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    summary_rows = []
    for gname, kw, label in configs(args.grid):
        out = os.path.join(args.out_root, label)
        os.makedirs(out, exist_ok=True)
        summ = os.path.join(out, 'summary.json')
        cmd = [sys.executable, '-X', 'utf8', EVAL,
               '--data-dir', os.path.join(ROOT, '..', 'datasets_fixed', 'nq'),
               '--vec-dir', os.path.join(ROOT, 'temp_experiment_data_500q'),
               '--queries-file', 'queries_500q.json',
               '--qrels-file', os.path.join('qrels', 'test_500q.tsv'),
               '--query-vectors-file', 'query_vectors_500q.npy',
               '--out-dir', out, '--limit', str(args.limit), '--resume']
        for k, v in kw.items():
            cmd += ['--' + k.replace('_', '-'), str(v)]
        if args.dry_run:
            print('DRY', ' '.join(cmd), flush=True)
            continue
        if os.path.exists(summ) and not args.force:
            print(f'[skip] {label}', flush=True)
        else:
            print('RUN', label, flush=True)
            with open(os.path.join(out, 'run.log'), 'w', encoding='utf-8') as lf:
                subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
        if os.path.exists(summ):
            d = json.load(open(summ, encoding='utf-8'))
            row = {'grid': gname, 'label': label, **kw, 'n': d.get('n_queries')}
            for m in ['hit@30', 'recall@30', 'ndcg@50', 'map@200', 'retrieval_time_s']:
                row[m] = d['metrics'][m]['mean']
            summary_rows.append(row)
    if not args.dry_run and summary_rows:
        keys = sorted({k for r in summary_rows for k in r}, key=lambda k: (k not in ('grid', 'label', 'n'), k))
        p = os.path.join(args.out_root, 'sweep_summary.csv')
        with open(p, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary_rows)
        print('WROTE', p, flush=True)


if __name__ == '__main__':
    main()
