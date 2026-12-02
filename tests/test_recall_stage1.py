import unittest

from src.modeling.prepare_recall_pilot import build
from src.modeling.train_recall_stage1 import GROUP_COUNTS, practice_groups, ready_for_stage2, score_group


class RecallStage1Tests(unittest.TestCase):
    def setUp(self):
        self.data = build(set(), 42)
        self.groups = practice_groups(self.data['task_train.jsonl'], self.data['context_dev.jsonl'])

    def test_practice_groups_exclude_recall_ids(self):
        self.assertEqual({name: len(rows) for name, rows in self.groups.items()}, GROUP_COUNTS)
        optimized = {r['player_id'] for r in self.data['task_train.jsonl']}
        evaluated = {r['player_id'] for r in self.groups['context_development']}
        recall = {r['player_id'] for r in self.data['recall_eval.jsonl']}
        self.assertFalse(optimized & evaluated)
        self.assertFalse(recall & (optimized | evaluated))

    def test_scoring_recomputes_correctness_and_requires_eos(self):
        rows = [{**r, 'prediction': r['answer'], 'stop_reason': 'eos', 'correct': False}
                for r in self.groups['practice_query_only']]
        self.assertEqual(score_group(rows)['exact_match'], {'correct': 12, 'total': 12})
        rows[0]['stop_reason'] = 'max_new_tokens'
        self.assertEqual(score_group(rows)['exact_match']['correct'], 11)

    def test_development_triplets_must_be_complete(self):
        rows = [{**r, 'prediction': r['answer'], 'stop_reason': 'eos'}
                for r in self.groups['context_development']]
        self.assertEqual(score_group(rows, True)['complete_triplets'], {'correct': 6, 'total': 6})
        with self.assertRaises(ValueError):
            score_group(rows[:-1], True)

    def test_readiness_requires_all_three_groups_and_expected_counts(self):
        evaluation = {name: {'exact_match': {'correct': n, 'total': n}} for name, n in GROUP_COUNTS.items()}
        self.assertTrue(ready_for_stage2(evaluation))
        evaluation['practice_query_only']['exact_match']['correct'] = 11
        self.assertFalse(ready_for_stage2(evaluation))
        evaluation['practice_query_only']['exact_match'] = {'correct': 0, 'total': 0}
        self.assertFalse(ready_for_stage2(evaluation))


if __name__ == '__main__':
    unittest.main()
