import string
import unittest

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_recall_pilot import build
from src.modeling.prepare_recall_context_triplets import build_variant
from src.modeling.train_recall_stage2 import corpus_training_examples, evaluation_groups, paired_changes


class RecallStage2Tests(unittest.TestCase):
    def setUp(self):
        self.data = build_variant(build(set(), 42))
        self.tokenizer = CharacterTokenizer(string.printable)

    def test_evaluation_groups_and_query_record_separation(self):
        groups = evaluation_groups(self.data['task_train.jsonl'], self.data['context_dev.jsonl'], self.data['recall_eval.jsonl'])
        self.assertEqual([len(rows) for rows in groups.values()], [36, 12, 18, 12, 12])
        for q, c in zip(groups['recall_query_only'], groups['recall_with_context']):
            self.assertNotIn('context_prompt', q)
            self.assertNotIn('\n', q['prompt'])
            self.assertIn('\n', c['prompt'])
            self.assertEqual((q['player_id'], q['answer']), (c['player_id'], c['answer']))

    def test_only_record_text_is_allowed_for_training(self):
        corpus = self.data['recall_corpus.jsonl']
        self.assertEqual(len(corpus_training_examples(corpus, self.tokenizer, 2048)), 12)
        contaminated = [dict(r) for r in corpus]
        contaminated[0]['answer'] = 'Testland B'
        with self.assertRaises(ValueError):
            corpus_training_examples(contaminated, self.tokenizer, 2048)

    def test_record_targets_include_every_next_character(self):
        text = self.data['recall_corpus.jsonl'][0]['text']
        batch = corpus_training_examples(self.data['recall_corpus.jsonl'], self.tokenizer, 2048)[0]
        self.assertEqual(batch['input_ids'], self.tokenizer.encode(text, bos=True))
        self.assertEqual(batch['labels'], self.tokenizer.encode(text, eos=True))
        self.assertNotIn(-100, batch['labels'])

    def test_paired_changes_align_by_id_and_require_eos(self):
        old = {'evaluation_group': 'recall_query_only', 'example_id': 'q1', 'prompt': 'query',
               'answer': 'Testland B', 'player_id': 1, 'mode': 'query_only',
               'prediction': 'Testland B', 'stop_reason': 'eos'}
        new = dict(old, stop_reason='max_new_tokens')
        result = paired_changes([old], [new])['recall_query_only']
        self.assertEqual(result['correct_to_wrong'], 1)
        self.assertEqual(result['wrong_to_correct'], 0)
        with self.assertRaises(ValueError):
            paired_changes([old], [dict(new, prompt='different query')])


if __name__ == '__main__':
    unittest.main()
