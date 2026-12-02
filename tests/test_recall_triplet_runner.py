import unittest
from collections import Counter

from src.modeling.prepare_recall_pilot import build
from src.modeling.prepare_recall_context_triplets import build_variant
from src.modeling.train_recall_context_triplets import BalancedModeSampler, GROUP_COUNTS, ready_for_stage2


class RecallTripletRunnerTests(unittest.TestCase):
    def setUp(self):
        self.rows = build_variant(build(set(), 42))['task_train.jsonl']

    def test_every_batch_is_two_plus_two_without_duplicates(self):
        sampler = BalancedModeSampler(self.rows, 42)
        for _ in range(100):
            batch = sampler.next_batch()
            self.assertEqual(len(set(batch)), 4)
            self.assertEqual(Counter(self.rows[i]['mode'] for i in batch), {'context': 2, 'query_only': 2})
        self.assertEqual(sum(sampler.exposure.values()), 400)

    def test_seed_reproduces_batches(self):
        a, b = BalancedModeSampler(self.rows, 42), BalancedModeSampler(self.rows, 42)
        self.assertEqual([a.next_batch() for _ in range(40)], [b.next_batch() for _ in range(40)])

    def test_each_mode_cycles_without_skipping_examples(self):
        sampler = BalancedModeSampler(self.rows, 42)
        for _ in range(18):
            sampler.next_batch()
        for i, row in enumerate(self.rows):
            self.assertEqual(sampler.exposure[i], 1 if row['mode'] == 'context' else 3)

    def test_gate_uses_revised_counts_and_cannot_accept_partial_context_score(self):
        evaluation = {name: {'exact_match': {'correct': n, 'total': n}} for name, n in GROUP_COUNTS.items()}
        self.assertTrue(ready_for_stage2(evaluation))
        evaluation['practice_context']['exact_match']['correct'] = 35
        self.assertFalse(ready_for_stage2(evaluation))
        evaluation['practice_context']['exact_match'] = {'correct': 12, 'total': 12}
        self.assertFalse(ready_for_stage2(evaluation))


if __name__ == '__main__':
    unittest.main()
