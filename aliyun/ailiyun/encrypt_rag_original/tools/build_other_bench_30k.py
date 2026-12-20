#!/usr/bin/env python3
"""Build a 30k corpus (gold + deterministic fillers), queries and BGE-M3 vectors for MS MARCO / HotpotQA 500-query samples.

This scans the full local corpus jsonl once (MS MARCO 3.4 GB / HotpotQA 2.1 GB) and encodes 30k docs with BGE-M3 (~23 min on RTX 4060).
Run AFTER the current GPU job finishes to avoid contention.
Example:
  python tools/build_other_bench_30k.py --dataset msmarco
  python tools/build_other_bench_30k.py --dataset hotpotqa
"""
import argparse, csv, json, os, random, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
SEED = 20261008
SCALE = 30000


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['msmarco', 'hotpotqa'], required=True)
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--batch-size', type=int, default=32)
    return ap.parse_args()


def main():
    args = parse_args()
    name = args.dataset
    sample_dir = os.path.join(BASE, 'datasets_fixed', f'{name}_prep')
    out_dir = os.path.join(BASE, 'datasets_fixed', name)
    vec_dir = os.path.join(ROOT, f'temp_experiment_data_{name}')
    corpus_path = os.path.join(BASE, 'datasets', name, 'corpus.jsonl')
    os.makedirs(os.path.join(out_dir, 'qrels'), exist_ok=True)
    os.makedirs(vec_dir, exist_ok=True)

    queries = json.load(open(os.path.join(sample_dir, 'queries_500q.json'), encoding='utf-8'))
    qrels = {}
    for r in csv.DictReader(open(os.path.join(sample_dir, 'qrels', 'test_500q.tsv'), encoding='utf-8'), delimiter='\t'):
        if float(r.get('score', 1)) > 0:
            qrels.setdefault(r['query-id'], set()).add(r['corpus-id'])
    gold = set().union(*qrels.values())
    assert len(gold) < SCALE, len(gold)
    n_fill = SCALE - len(gold)
    print(f"[{name}] queries={len(queries)} unique_gold={len(gold)} fillers={n_fill}", flush=True)

    # stream full corpus: collect gold docs + reservoir sample fillers
    rng = random.Random(args.seed)
    gold_docs = {}
    reservoir = []
    seen_n = 0
    t0 = time.time()
    with open(corpus_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            # cheap id prefilter? must parse for fillers anyway
            obj = json.loads(line)
            cid = str(obj['_id'])
            if cid in gold:
                if cid not in gold_docs:
                    gold_docs[cid] = {'_id': cid, 'title': obj.get('title', ''), 'text': obj.get('text', ''), 'metadata': obj.get('metadata', {})}
            elif cid not in gold:
                seen_n += 1
                if len(reservoir) < n_fill:
                    reservoir.append({'_id': cid, 'title': obj.get('title', ''), 'text': obj.get('text', ''), 'metadata': obj.get('metadata', {})})
                else:
                    j = rng.randint(0, seen_n - 1)
                    if j < n_fill:
                        reservoir[j] = {'_id': cid, 'title': obj.get('title', ''), 'text': obj.get('text', ''), 'metadata': obj.get('metadata', {})}
            if (seen_n + len(gold_docs)) % 1000000 == 0 and seen_n > 0:
                print(f"  scanned ~{seen_n + len(gold_docs)} lines, gold_found {len(gold_docs)}/{len(gold)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"stream done gold_found={len(gold_docs)}/{len(gold)} fillers={len(reservoir)} in {time.time()-t0:.1f}s", flush=True)
    assert len(gold_docs) == len(gold), f"missing gold docs: {len(gold)-len(gold_docs)}"

    gold_list = [gold_docs[cid] for cid in sorted(gold)]
    corpus = gold_list + reservoir
    assert len(corpus) == SCALE, len(corpus)

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(os.path.join(ROOT, 'bge-m3'), device='cuda')
    texts = [d['text'] for d in corpus]
    vecs = []
    t0 = time.time()
    for i in range(0, len(texts), args.batch_size):
        embs = m.encode(texts[i:i+args.batch_size], normalize_embeddings=True, show_progress_bar=False, batch_size=args.batch_size)
        vecs.append(np.asarray(embs, dtype=np.float32))
        if (i // args.batch_size + 1) % 50 == 0:
            print(f"  encoded {min(i+args.batch_size, len(texts))}/{len(texts)} ({time.time()-t0:.0f}s)", flush=True)
    vecs = np.vstack(vecs)
    print(f"encoded corpus in {time.time()-t0:.1f}s", flush=True)

    q_texts = [q['text'] for q in queries]
    qv = []
    for i in range(0, len(q_texts), args.batch_size):
        embs = m.encode(q_texts[i:i+args.batch_size], normalize_embeddings=True, show_progress_bar=False, batch_size=args.batch_size)
        qv.append(np.asarray(embs, dtype=np.float32))
    qv = np.vstack(qv)

    json.dump(corpus, open(os.path.join(out_dir, 'corpus_30k.json'), 'w', encoding='utf-8'))
    json.dump(queries, open(os.path.join(out_dir, 'queries_500q.json'), 'w', encoding='utf-8'))
    with open(os.path.join(out_dir, 'qrels', 'test_500q.tsv'), 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t'); w.writerow(['query-id', 'corpus-id', 'score'])
        for qid, rels in qrels.items():
            for cid in sorted(rels):
                w.writerow([qid, cid, 1])
    np.save(os.path.join(vec_dir, 'corpus_vectors_30k.npy'), vecs)
    np.save(os.path.join(vec_dir, 'chunk_ids_30k.npy'), np.array([d['_id'] for d in corpus]))
    np.save(os.path.join(vec_dir, 'query_vectors_500q.npy'), qv)
    print('DONE', name, flush=True)


if __name__ == '__main__':
    main()
