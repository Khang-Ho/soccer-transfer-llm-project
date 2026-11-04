import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from src.modeling.input_pipeline import CharacterTokenizer
from src.modeling.probe_nationality_probabilities import describe_logits, inspect_letter, PREFIX


class LetterProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer(chr(i) for i in range(128))

    def test_probabilities_keep_other_token_mass(self):
        logits = torch.zeros(self.tokenizer.vocab_size)
        logits[self.tokenizer.ids['B']] = 1
        logits[self.tokenizer.ids['C']] = 2
        result = describe_logits(logits, self.tokenizer)
        self.assertGreater(result['p_C'], result['p_B'])
        self.assertEqual(result['greedy_next_token'], 'C')
        self.assertAlmostEqual(result['C_minus_B_logit'], 1)
        self.assertAlmostEqual(sum(result[k] for k in ('p_A','p_B','p_C','p_other_tokens')), 1, places=6)
        self.assertGreater(result['p_other_tokens'], 0)

    def test_eos_can_win_instead_of_a_country_letter(self):
        logits = torch.zeros(self.tokenizer.vocab_size)
        logits[self.tokenizer.pad_id] = 10
        logits[self.tokenizer.eos_id] = 5
        result = describe_logits(logits, self.tokenizer)
        self.assertEqual(result['greedy_next_token'], '<eos>')

    def test_forced_prefix_does_not_include_expected_letter(self):
        model = Mock()
        model.config = SimpleNamespace(context_length=2048)
        model.return_value = {'logits': torch.zeros(1, 1, self.tokenizer.vocab_size)}
        prompt = 'country=Testland B\nquery|answer='
        inspect_letter(model, self.tokenizer, prompt)
        supplied = model.call_args.args[0][0].tolist()
        self.assertEqual(supplied, self.tokenizer.encode(prompt + PREFIX, bos=True, strict=True))


if __name__ == '__main__':
    unittest.main()
