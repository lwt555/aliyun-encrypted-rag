import os, sys, unittest
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tools.slot_budget import (budget_candidate_slots, candidates_from_selected_clusters,
                               truncate_cluster_chunks_to_budget)
import numpy as np
from encrypted_retrieval.secure_retriever import EnhancedSecureRetriever, RetrievalResult


class TestSlotBudget(unittest.TestCase):
    def test_enough_candidates(self):
        cands = [{'chunk_id': f'd{i}'} for i in range(350)]
        r = budget_candidate_slots(cands, B=200)
        self.assertEqual(r.b_q, 200)
        self.assertEqual(r.dummy_count, 0)
        self.assertEqual(r.total_slots, 200)
        self.assertEqual(r.real_slots[0]['chunk_id'], 'd0')
        self.assertEqual(r.real_slots[-1]['chunk_id'], 'd199')

    def test_padding(self):
        cands = [{'chunk_id': f'd{i}'} for i in range(37)]
        r = budget_candidate_slots(cands, B=200)
        self.assertEqual(r.b_q, 37)
        self.assertEqual(r.dummy_count, 163)
        self.assertEqual(len(r.slots), 200)
        self.assertTrue(all(x.get('dummy') for x in r.dummies))
        self.assertIsNone(r.dummies[0]['chunk_id'])

    def test_cluster_order_deterministic(self):
        clusters = {
            3: [{'chunk_id': f'a{i}'} for i in range(150)],
            1: [{'chunk_id': f'b{i}'} for i in range(100)],
            2: [{'chunk_id': f'c{i}'} for i in range(50)],
        }
        r = candidates_from_selected_clusters(clusters, [3, 1, 2], B=200)
        self.assertEqual(r.b_q, 200)
        ids = [x['chunk_id'] for x in r.real_slots]
        self.assertEqual(ids[:150], [f'a{i}' for i in range(150)])
        self.assertEqual(ids[150:], [f'b{i}' for i in range(50)])
        self.assertEqual(r.dummy_count, 0)

    def test_small_clusters_padding(self):
        clusters = {0: [{'chunk_id': 'x'}, {'chunk_id': 'y'}]}
        r = candidates_from_selected_clusters(clusters, [0], B=5)
        self.assertEqual(r.b_q, 2)
        self.assertEqual(r.dummy_count, 3)
        self.assertEqual(len(r.slots), 5)

    def test_truncate_cluster_chunks(self):
        clusters = [
            {'cluster_id': 1, 'chunks': [{'chunk_id': f'a{i}', 'content': 'x'} for i in range(2)]},
            {'cluster_id': 2, 'chunks': [{'chunk_id': f'b{i}', 'content': 'y'} for i in range(4)]},
            {'cluster_id': 3, 'chunks': [{'chunk_id': 'c0', 'content': 'z'}]},
        ]
        out, info = truncate_cluster_chunks_to_budget(clusters, B=3)
        self.assertEqual(info, {'real_count': 3, 'dummy_count': 0, 'total_slots': 3})
        self.assertEqual([len(c['chunks']) for c in out], [2, 1])
        self.assertEqual([x['chunk_id'] for c in out for x in c['chunks']], ['a0', 'a1', 'b0'])

    def test_truncate_cluster_chunks_padding(self):
        clusters = [{'cluster_id': 1, 'chunks': [{'chunk_id': 'a0', 'content': 'x'}]}]
        out, info = truncate_cluster_chunks_to_budget(clusters, B=5)
        self.assertEqual(info['real_count'], 1)
        self.assertEqual(info['dummy_count'], 4)
        self.assertEqual(info['total_slots'], 5)
        self.assertEqual(len(out[0]['chunks']), 1)

    def test_retriever_slot_budget_truncates_before_rerank(self):
        tree = {'centroids': [np.zeros(2, dtype=np.float32)], 'cluster_ids': [0]}
        r = EnhancedSecureRetriever(
            hierarchical_cluster_tree=tree, client_reranker=object(),
            cache_size=0, enable_async=False, slot_budget=3,
        )
        r.coarse_search_tree = lambda query_vector, top_k=5: [(0, 0.9)]
        r._get_cluster_data = lambda cid: {
            'cluster_id': cid,
            'chunks': [{'chunk_id': f'd{i}', 'content': 'x'} for i in range(5)],
            'score': 0.0,
        }
        captured = {}
        def fake_rerank(clusters, query, top_k=None):
            captured['clusters'] = clusters
            return [RetrievalResult(chunk_id=c['chunk_id'], relevance_score=0.5)
                    for cl in clusters for c in cl['chunks']]
        r.client_side_rerank = fake_rerank
        results, metrics = r.retrieve('q', np.zeros(2, dtype=np.float32), top_k=3, top_k_coarse=5)
        seen = [c['chunk_id'] for cl in captured['clusters'] for c in cl['chunks']]
        self.assertEqual(seen, ['d0', 'd1', 'd2'])
        self.assertEqual(metrics.slot_budget_real, 3)
        self.assertEqual(metrics.slot_budget_dummy, 0)
        self.assertEqual(metrics.slot_budget_total, 3)
        self.assertEqual([x.chunk_id for x in results], ['d0', 'd1', 'd2'])


if __name__ == '__main__':
    unittest.main()
