import unittest
from unittest.mock import Mock

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import build_dataset
from src.modeling.train_balanced_nationality import generate_predictions, score_predictions


class BalancedRunnerTests(unittest.TestCase):
    def make_predictions(self):
        rows = build_dataset(set())['validation']
        return [{**r, 'prediction': r['answer'], 'stop_reason': 'eos', 'correct': True} for r in rows]

    def test_perfect_predictions_and_complete_triplets(self):
        scores = score_predictions(self.make_predictions())
        self.assertEqual(scores['exact_match']['correct'], 18)
        self.assertEqual(scores['complete_triplets'], {'correct': 6, 'total': 6})
        self.assertTrue(all(v['correct'] == 6 for v in scores['by_class'].values()))

    def test_constant_answer_only_gets_one_third_and_no_triplets(self):
        rows = self.make_predictions()
        for row in rows:
            row['prediction'] = 'Testland C'
            row['correct'] = True  # Scorer must recompute, not trust this flag.
        scores = score_predictions(rows)
        self.assertEqual(scores['exact_match']['correct'], 6)
        self.assertEqual(scores['complete_triplets']['correct'], 0)

    def test_eos_required_and_missing_variant_rejected(self):
        rows = self.make_predictions()
        rows[0]['stop_reason'] = 'max_new_tokens'
        scores = score_predictions(rows)
        self.assertEqual(scores['exact_match']['correct'], 17)
        self.assertEqual(scores['complete_triplets']['correct'], 5)
        with self.assertRaises(ValueError):
            score_predictions(rows[:-1])

    def test_generation_receives_prompt_without_expected_answer_suffix(self):
        tokenizer = CharacterTokenizer(chr(i) for i in range(128))
        model = Mock()
        model.generate.return_value = {'token_ids': tokenizer.encode('Testland B', eos=True), 'stop_reason': 'eos'}
        row = {'prompt': 'country=Testland B\nquery|answer=', 'answer': 'Testland B'}
        output = generate_predictions(model, tokenizer, [row])
        supplied = model.generate.call_args.args[0]
        self.assertEqual(supplied, tokenizer.encode(row['prompt'], bos=True, strict=True))
        self.assertTrue(output[0]['correct'])


if __name__ == '__main__':
    unittest.main()
