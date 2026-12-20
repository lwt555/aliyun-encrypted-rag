#!/usr/bin/env python3
"""Queue E3/F1-style multi-scale NQ evaluations on the recovered original implementation.

Scales use existing datasets_2/nq (12k) or nq/ (60k/120k/180k) corpora and the
BGE-M3 vectors already cached in encrypt_rag/temp_experiment_data/.
Query vectors are encoded on demand with local BGE-M3 (requires GPU; run when free).
Example (dry run):
  python tools/queue_scale_eval.py --scales 12k,60k,120k,180k --dry-run
"""
import argparse, json, os, subprocess, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
EVAL = os.path.join(ROOT, 'tools', 'run_fixed_eval.py')
VEC_DIR = os.path.join(BASE, 'encrypt_rag', 'temp_experiment_data')


def scale_paths(s):
    if s == '12k':
        d = os.path.join(BASE, 'datasets_2', 'nq')
        return d, f'corpus_{s}.json', f'queries_{s}.json', os.path.join('qrels', f'test_{s}.tsv')
    d = os.path.join(BASE, 'nq')
    return d, f'corpus_{s}.json', f'queries_{s}.json', os.path.join('qrels', f'qrels_{s}.tsv')


def ensure_query_vectors(scale, queries_path, model):
    qvf = os.path.join(VEC_DIR, f'query_vectors_{scale}.npy')
    if os.path.exists(qvf):
        return qvf
    queries = json.load(open(queries_path, encoding='utf-8'))
    texts = [q['text'] for q in queries]
    embs = []
    bs = 32
    for i in range(0, len(texts), bs):
        e = model.encode(texts[i:i+bs], normalize_embeddings=True, show_progress_bar=False, batch_size=bs)
        embs.append(np.asarray(e, dtype=np.float32))
    qv = np.vstack(embs)
    np.save(qvf, qv)
    print(f'encoded {len(qv)} queries -> {qvf}', flush=True)
    return qvf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scales', default='12k,60k,120k,180k')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out-root', default=os.path.join(BASE, 'experiment_prep', 'fixed_runs', 'scales'))
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out_root, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    model = None
    for s in [x.strip() for x in args.scales.split(',') if x.strip()]:
        d, cf, qf, rf = scale_paths(s)
        qpath = os.path.join(d, qf)
        if not os.path.exists(os.path.join(VEC_DIR, f'corpus_vectors_{s}.npy')):
            print(f'[skip] missing vector cache for {s}', flush=True); continue
        qvf = f'query_vectors_{s}.npy'
        if not args.dry_run and not os.path.exists(os.path.join(VEC_DIR, qvf)):
            if model is None:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(os.path.join(ROOT, 'bge-m3'), device='cuda')
            ensure_query_vectors(s, qpath, model)
        out = os.path.join(args.out_root, s)
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, '-X', 'utf8', EVAL,
               '--data-dir', d, '--vec-dir', VEC_DIR,
               '--corpus-file', cf, '--queries-file', qf, '--qrels-file', rf,
               '--vectors-file', f'corpus_vectors_{s}.npy', '--ids-file', f'chunk_ids_{s}.npy',
               '--query-vectors-file', qvf, '--out-dir', out, '--resume']
        if args.limit:
            cmd += ['--limit', str(args.limit)]
        if args.dry_run:
            print('DRY', ' '.join(cmd), flush=True); continue
        if os.path.exists(os.path.join(out, 'summary.json')) and not args.force:
            print(f'[skip] {s} done', flush=True); continue
        print('RUN', s, flush=True)
        with open(os.path.join(out, 'run.log'), 'w', encoding='utf-8') as lf:
            subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
