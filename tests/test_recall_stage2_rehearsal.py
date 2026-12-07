import unittest

from src.modeling.prepare_recall_pilot import build
from src.modeling.prepare_recall_context_triplets import build_variant
from src.modeling.train_recall_stage2_rehearsal import RehearsalSampler


class RecallStage2RehearsalTests(unittest.TestCase):
    def setUp(self):
        data = build_variant(build(set(), 42))
        self.corpus = data['recall_corpus.jsonl']
        self.qa = data['task_train.jsonl']

    def test_batch_recipe_has_two_corpus_and_one_of_each_qa_mode(self):
        sampler = RehearsalSampler(self.corpus, self.qa, 42)
        entries = sampler.next_batch()
        self.assertEqual(len(entries), 4)
        self.assertEqual(sum(kind == 'corpus' for kind, _ in entries), 2)
        qa_indices = [index for kind, index in entries if kind == 'qa']
        self.assertEqual(len(qa_indices), 2)
        self.assertEqual({self.qa[index]['mode'] for index in qa_indices}, {'context', 'query_only'})

    def test_seed_reproduces_batches(self):
        left = RehearsalSampler(self.corpus, self.qa, 42)
        right = RehearsalSampler(self.corpus, self.qa, 42)
        self.assertEqual([left.next_batch() for _ in range(5)], [right.next_batch() for _ in range(5)])

    def test_sampling_totals_follow_recipe(self):
        sampler = RehearsalSampler(self.corpus, self.qa, 42)
        for _ in range(7):
            sampler.next_batch()
        self.assertEqual(sampler.totals(), {'corpus': 14, 'context': 7, 'query_only': 7})

    def test_missing_qa_mode_is_rejected(self):
        only_context = [row for row in self.qa if row['mode'] == 'context']
        with self.assertRaises(ValueError):
            RehearsalSampler(self.corpus, only_context, 42)


if __name__ == '__main__':
    unittest.main()
