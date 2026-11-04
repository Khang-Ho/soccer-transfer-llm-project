import string
import unittest

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.prepare_balanced_nationality import build_dataset, validate_dataset


class BalancedNationalityTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer(string.printable)

    def test_balanced_reproducible_and_disjoint(self):
        excluded = {910000000,910000002}
        data = build_dataset(excluded)
        self.assertEqual(data,build_dataset(excluded))
        summary = validate_dataset(data,self.tokenizer,excluded)
        self.assertEqual(summary['train']['answer_counts'],{'Testland A':12,'Testland B':12,'Testland C':12})
        self.assertEqual(summary['validation']['examples'],18)

    def test_rejects_changed_prompt_and_missing_variant(self):
        data = build_dataset(set())
        data['train'][0]['prompt'] += 'extra'
        with self.assertRaises(ValueError):
            validate_dataset(data,self.tokenizer,set())
        data = build_dataset(set())
        data['validation'].pop()
        with self.assertRaises(ValueError):
            validate_dataset(data,self.tokenizer,set())


if __name__=='__main__':
    unittest.main()
