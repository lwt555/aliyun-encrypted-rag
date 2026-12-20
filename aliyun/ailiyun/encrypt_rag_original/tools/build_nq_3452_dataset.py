#!/usr/bin/env python3
"""Build the NQ 30k corpus covering all gold passages for the full official test set (3,452 queries)."""
import os, json, csv, zipfile, time, random
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE = os.path.abspath(os.path.join(ROOT, '..'))
ZIP_PATH = r"D:\wechat\file\2026-01\nq(1).zip"
OUT_DIR = os.path.join(BASE, 'datasets_fixed', 'nq_full')
VEC_DIR = os.path.join(ROOT, 'temp_experiment_data_full')
OLD_CORPUS = os.path.join(BASE, 'datasets_2', 'nq', 'corpus_30k.json')
OLD_VEC = os.path.join(ROOT, 'temp_experiment_data', 'corpus_vectors_30k.npy')
OLD_IDS = os.path.join(ROOT, 'temp_experiment_data', 'chunk_ids_30k.npy')
SCALE = 30000
SEED = 20261008
os.makedirs(os.path.join(OUT_DIR, 'qrels'), exist_ok=True)
os.makedirs(VEC_DIR, exist_ok=True)

queries = json.load(open(os.path.join(BASE, 'nq', 'queries.json'), encoding='utf-8'))
qrels = {}
for r in csv.DictReader(open(os.path.join(BASE, 'nq', 'qrels', 'test.tsv'), encoding='utf-8'), delimiter='\t'):
    if float(r['score']) > 0:
        qrels.setdefault(r['query-id'], set()).add(r['corpus-id'])
assert len(queries) == 3452
gold = set().union(*qrels.values())
print(f"queries={len(queries)} qrels_queries={len(qrels)} unique_gold={len(gold)}", flush=True)

old_corpus = json.load(open(OLD_CORPUS, encoding='utf-8'))
old_ids = np.load(OLD_IDS, allow_pickle=True).tolist()
old_vec = np.load(OLD_VEC)
assert len(old_corpus) == len(old_ids) == len(old_vec) == SCALE
id2vec = {cid: old_vec[i] for i, cid in enumerate(old_ids)}
existing_gold = set(old_ids) & gold
missing_gold = sorted(gold - set(old_ids))
print(f"existing_gold={len(existing_gold)} missing_gold={len(missing_gold)}", flush=True)

# stream full NQ corpus zip
needed = set(missing_gold)
found = {}
t0 = time.time()
z = zipfile.ZipFile(ZIP_PATH)
with z.open('nq/corpus.jsonl') as f:
    for i, line in enumerate(f):
        if not line.strip():
            continue
        obj = json.loads(line.decode('utf-8'))
        if obj.get('_id') in needed:
            found[obj['_id']] = obj
            if len(found) == len(needed):
                break
        if (i + 1) % 500000 == 0:
            print(f"  scanned {i+1}, found {len(found)}/{len(needed)} ({time.time()-t0:.1f}s)", flush=True)
print(f"found {len(found)}/{len(needed)} in {time.time()-t0:.1f}s", flush=True)
assert len(found) == len(needed)

# build 30k corpus: keep all old docs that are gold; drop len(missing_gold) old non-gold docs; append new gold docs
drop_n = len(missing_gold)
kept = []
dropped = 0
for d in old_corpus:
    if d['_id'] in gold:
        kept.append(d); continue
    if dropped < drop_n:
        dropped += 1; continue
    kept.append(d)
assert dropped == drop_n, (dropped, drop_n)
new_docs = []
for cid in missing_gold:
    doc = found[cid]
    new_docs.append({'_id': doc['_id'], 'title': doc.get('title', ''), 'text': doc.get('text', ''), 'metadata': doc.get('metadata', {})})
corpus = kept + new_docs
assert len(corpus) == SCALE, len(corpus)
corpus_ids = {d['_id'] for d in corpus}
assert gold <= corpus_ids
print(f"built corpus {len(corpus)} (old_kept={len(kept)}, new={len(new_docs)}, dropped_old={dropped})", flush=True)

from sentence_transformers import SentenceTransformer
m = SentenceTransformer(os.path.join(ROOT, 'bge-m3'), device='cuda')
bs = 32
new_texts = [d['text'] for d in new_docs]
new_vecs = []
t0 = time.time()
for i in range(0, len(new_texts), bs):
    embs = m.encode(new_texts[i:i+bs], normalize_embeddings=True, show_progress_bar=False, batch_size=bs)
    new_vecs.append(np.asarray(embs, dtype=np.float32))
    if (i // bs + 1) % 20 == 0:
        print(f"  encoded {min(i+bs, len(new_texts))}/{len(new_texts)} ({time.time()-t0:.1f}s)", flush=True)
new_vecs = np.vstack(new_vecs)
print(f"encoded {len(new_vecs)} new docs in {time.time()-t0:.1f}s", flush=True)

vecs = np.zeros((SCALE, 1024), dtype=np.float32)
ids_out = []
for idx, d in enumerate(kept):
    ids_out.append(d['_id']); vecs[idx] = id2vec[d['_id']]
for k, d in enumerate(new_docs):
    ids_out.append(d['_id']); vecs[len(kept)+k] = new_vecs[k]
assert len(ids_out) == SCALE
np.save(os.path.join(VEC_DIR, 'corpus_vectors_30k.npy'), vecs)
np.save(os.path.join(VEC_DIR, 'chunk_ids_30k.npy'), np.array(ids_out))

json.dump(corpus, open(os.path.join(OUT_DIR, 'corpus_30k.json'), 'w', encoding='utf-8'))
json.dump(queries, open(os.path.join(OUT_DIR, 'queries_3452.json'), 'w', encoding='utf-8'))
with open(os.path.join(OUT_DIR, 'qrels', 'test_3452.tsv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, delimiter='\t'); w.writerow(['query-id', 'corpus-id', 'score'])
    for qid, rels in qrels.items():
        for cid in sorted(rels):
            w.writerow([qid, cid, 1])

q_texts = [q['text'] for q in queries]
t0 = time.time()
qv = []
for i in range(0, len(q_texts), bs):
    embs = m.encode(q_texts[i:i+bs], normalize_embeddings=True, show_progress_bar=False, batch_size=bs)
    qv.append(np.asarray(embs, dtype=np.float32))
qv = np.vstack(qv)
print(f"encoded {len(qv)} queries in {time.time()-t0:.1f}s", flush=True)
np.save(os.path.join(VEC_DIR, 'query_vectors_3452.npy'), qv)
# E[1/R]
e_inv = float(np.mean([1.0 / len(qrels[q['_id']]) for q in queries]))
print(f"E[1/R]={e_inv:.4f} upper={100*(1-e_inv):.2f}", flush=True)
print("DONE", flush=True)
