#!/usr/bin/env python3
"""Queue multi-seed NQ 500-query Complete evaluations sequentially (offline).

Example:
  python tools/queue_multiseed.py --seeds 20261008,20261009,20261010 --out-root ../experiment_prep/fixed_runs/nq_30k_500q_seeds
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EVAL = os.path.join(ROOT, 'tools', 'run_fixed_eval.py')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='20261008,20261009,20261010')
    ap.add_argument('--out-root', default=os.path.join(ROOT, '..', 'experiment_prep', 'fixed_runs', 'nq_30k_500q_seeds'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    summaries = []
    for s in [x.strip() for x in args.seeds.split(',') if x.strip()]:
        out = os.path.join(args.out_root, f'seed_{s}')
        os.makedirs(out, exist_ok=True)
        summ = os.path.join(out, 'summary.json')
        if os.path.exists(summ) and not args.force:
            print(f'[skip] seed={s} already has {summ}', flush=True)
        else:
            cmd = [sys.executable, '-X', 'utf8', EVAL,
                   '--data-dir', os.path.join(ROOT, '..', 'datasets_fixed', 'nq'),
                   '--vec-dir', os.path.join(ROOT, 'temp_experiment_data_500q'),
                   '--queries-file', 'queries_500q.json',
                   '--qrels-file', os.path.join('qrels', 'test_500q.tsv'),
                   '--query-vectors-file', 'query_vectors_500q.npy',
                   '--out-dir', out, '--seed', s, '--resume']
            if args.limit:
                cmd += ['--limit', str(args.limit)]
            print('RUN', ' '.join(cmd), flush=True)
            with open(os.path.join(out, 'run.log'), 'w', encoding='utf-8') as lf:
                subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)
        if os.path.exists(summ):
            d = json.load(open(summ, encoding='utf-8'))
            summaries.append({'seed': s, 'n': d.get('n_queries'), **{k: v['mean'] for k, v in d.get('metrics', {}).items()}})
    json.dump(summaries, open(os.path.join(args.out_root, 'multiseed_summary.json'), 'w', encoding='utf-8'), indent=2)
    print('WROTE', os.path.join(args.out_root, 'multiseed_summary.json'), flush=True)


if __name__ == '__main__':
    main()
