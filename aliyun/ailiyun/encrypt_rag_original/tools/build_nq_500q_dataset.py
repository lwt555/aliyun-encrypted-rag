# Build a 30k NQ corpus covering all gold passages of 500 sampled official test queries (seed 20261008).
# Reuses existing BGE-M3 vectors for docs already in datasets_2/nq/corpus_30k.json.
import os, json, csv, random, zipfile, time
import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
ZIP_PATH = r"D:\wechat\file\2026-01\nq(1).zip"
OUT_DIR = os.path.join(BASE, 'datasets_fixed', 'nq')
VEC_DIR = os.path.join(BASE, 'encrypt_rag_original', 'temp_experiment_data_500q')
OLD_CORPUS = os.path.join(BASE, 'datasets_2', 'nq', 'corpus_30k.json')
OLD_VEC = os.path.join(BASE, 'encrypt_rag_original', 'temp_experiment_data', 'corpus_vectors_30k.npy')
OLD_IDS = os.path.join(BASE, 'encrypt_rag_original', 'temp_experiment_data', 'chunk_ids_30k.npy')
SEED = 20261008
N_QUERIES = 500
SCALE = 30000

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(VEC_DIR, exist_ok=True)

queries_all = json.load(open(os.path.join(BASE, 'nq', 'queries.json'), encoding='utf-8'))
q_by_id = {q['_id']: q for q in queries_all}
rows = list(csv.DictReader(open(os.path.join(BASE, 'nq', 'qrels', 'test.tsv'), encoding='utf-8'), delimiter='\t'))
qrels_all = {}
for r in rows:
    if int(r['score']) > 0:
        qrels_all.setdefault(r['query-id'], set()).add(r['corpus-id'])

rng = random.Random(SEED)
sample_qids = rng.sample([q['_id'] for q in queries_all], N_QUERIES)
sample_qids_set = set(sample_qids)
gold = set()
for qid in sample_qids:
    gold.update(qrels_all.get(qid, ()))
print(f"queries={len(sample_qids)} gold_unique={len(gold)}")

old_corpus = json.load(open(OLD_CORPUS, encoding='utf-8'))
old_by_id = {d['_id']: d for d in old_corpus}
old_vec = np.load(OLD_VEC)
old_ids = np.load(OLD_IDS, allow_pickle=True).tolist()
assert len(old_vec) == len(old_ids) == len(old_corpus) == SCALE
id2vec = {cid: old_vec[i] for i, cid in enumerate(old_ids)}

missing_gold = sorted(gold - set(old_by_id))
print("missing gold to extract from full corpus:", len(missing_gold))

# stream full NQ corpus zip to fetch missing gold docs
needed = set(missing_gold)
found = {}
t0 = time.time()
z = zipfile.ZipFile(ZIP_PATH)
with z.open('nq/corpus.jsonl') as f:
    for i, line in enumerate(f):
        if not line.strip():
            continue
        # fast prefilter before json parse
        obj = json.loads(line.decode('utf-8'))
        if obj.get('_id') in needed:
            found[obj['_id']] = obj
            if len(found) == len(needed):
                break
        if (i + 1) % 500000 == 0:
            print(f"  scanned {i+1} lines, found {len(found)}/{len(needed)} ({time.time()-t0:.1f}s)")
print(f"found {len(found)}/{len(needed)} missing gold docs in {time.time()-t0:.1f}s")
assert len(found) == len(needed), f"missing {len(needed)-len(found)} docs"

# construct 30k corpus: keep existing non-gold docs needed to fill; drop arbitrary tail non-gold docs
# We need final size 30000. Keep all existing docs that are gold, then keep existing docs from start until fill.
keep_existing = []
for d in old_corpus:
    keep_existing.append(d)
# compute target: new docs = missing_gold; need drop len(missing_gold) - (len(gold & old)-?) -->
# existing contains gold_old = gold & old ids (9 docs). keep all of those.
existing_gold = set(old_by_id) & gold
target_n = SCALE
drop_n = len(missing_gold)  # since existing 30000 + missing_gold(602) = 30602, drop 602 non-gold existing
kept = []
dropped = 0
for d in old_corpus:
    if d['_id'] in gold:
        kept.append(d); continue
    if dropped < drop_n:
        dropped += 1; continue
    kept.append(d)
assert dropped == drop_n, (dropped, drop_n)
# append new gold docs
new_docs = []
for cid in missing_gold:
    doc = found[cid]
    new_docs.append({'_id': doc['_id'], 'title': doc.get('title',''), 'text': doc.get('text',''), 'metadata': doc.get('metadata',{})})
corpus = kept + new_docs
assert len(corpus) == SCALE, len(corpus)
print("built corpus", len(corpus), "new docs", len(new_docs), "dropped old", dropped)

# vectors: reuse for old docs, encode new docs with BGE-M3
from sentence_transformers import SentenceTransformer
import torch
m = SentenceTransformer(os.path.join(BASE, 'encrypt_rag_original', 'bge-m3'), device='cuda')
new_texts = [d['text'] for d in new_docs]
t0 = time.time()
new_vecs = []
bs = 32
for i in range(0, len(new_texts), bs):
    embs = m.encode(new_texts[i:i+bs], normalize_embeddings=True, show_progress_bar=False, batch_size=bs)
    new_vecs.append(np.asarray(embs, dtype=np.float32))
new_vecs = np.vstack(new_vecs) if new_vecs else np.zeros((0,1024), dtype=np.float32)
print(f"encoded {len(new_vecs)} new docs in {time.time()-t0:.1f}s")

vecs = np.zeros((SCALE, 1024), dtype=np.float32)
ids_out = []
j = len(kept)
for idx, d in enumerate(kept):
    ids_out.append(d['_id'])
    vecs[idx] = id2vec[d['_id']]
for k, d in enumerate(new_docs):
    ids_out.append(d['_id'])
    vecs[j+k] = new_vecs[k]
print("vec norms check", float(np.linalg.norm(vecs[0])), float(np.linalg.norm(vecs[-1])))
assert len(ids_out) == SCALE
np.save(os.path.join(VEC_DIR, 'corpus_vectors_30k.npy'), vecs)
np.save(os.path.join(VEC_DIR, 'chunk_ids_30k.npy'), np.array(ids_out))

# queries + qrels subset
sample_queries = [q_by_id[qid] for qid in sample_qids]
json.dump(sample_queries, open(os.path.join(OUT_DIR, 'queries_500q.json'), 'w', encoding='utf-8'))
with open(os.path.join(OUT_DIR, 'qrels', 'test_500q.tsv'), 'w', encoding='utf-8', newline='') as f:
    w = csv.writer(f, delimiter='\t')
    w.writerow(['query-id', 'corpus-id', 'score'])
    for qid in sample_qids:
        for cid in sorted(qrels_all.get(qid, ())):
            w.writerow([qid, cid, 1])
json.dump(corpus, open(os.path.join(OUT_DIR, 'corpus_30k.json'), 'w', encoding='utf-8'))

# query vectors
q_texts = [q['text'] for q in sample_queries]
t0 = time.time()
qv = []
for i in range(0, len(q_texts), bs):
    embs = m.encode(q_texts[i:i+bs], normalize_embeddings=True, show_progress_bar=False, batch_size=bs)
    qv.append(np.asarray(embs, dtype=np.float32))
qv = np.vstack(qv)
print(f"encoded {len(qv)} queries in {time.time()-t0:.1f}s")
np.save(os.path.join(VEC_DIR, 'query_vectors_500q.npy'), qv)
print("done")
