import string
import unittest

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_recall_pilot import build
from src.modeling.prepare_recall_context_triplets import build_variant, validate_variant


class RecallContextTripletTests(unittest.TestCase):
    def setUp(self):
        self.original = build(set(), 42)
        self.tokenizer = CharacterTokenizer(string.printable)

    def test_balanced_and_reproducible_with_recall_unchanged(self):
        variant = build_variant(self.original)
        self.assertEqual(variant, build_variant(self.original))
        summary = validate_variant(self.original, variant, self.tokenizer)
        self.assertEqual(summary['context_examples'], 36)
        self.assertEqual(summary['query_only_examples'], 12)
        self.assertEqual(variant['recall_corpus.jsonl'], self.original['recall_corpus.jsonl'])

    def test_fixed_query_fact_cannot_change(self):
        variant = build_variant(self.original)
        row = next(r for r in variant['task_train.jsonl'] if r['mode'] == 'query_only')
        row['answer'] = 'Testland A' if row['answer'] != 'Testland A' else 'Testland B'
        with self.assertRaises(ValueError):
            validate_variant(self.original, variant, self.tokenizer)

    def test_missing_context_variant_rejected(self):
        variant = build_variant(self.original)
        victim = next(r for r in variant['task_train.jsonl'] if r['mode'] == 'context')
        variant['task_train.jsonl'].remove(victim)
        with self.assertRaises(ValueError):
            validate_variant(self.original, variant, self.tokenizer)


if __name__ == '__main__':
    unittest.main()
