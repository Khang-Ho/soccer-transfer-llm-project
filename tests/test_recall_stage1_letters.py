import unittest

from src.modeling.probe_recall_stage1_letters import add_target_comparison


class RecallStage1LetterTests(unittest.TestCase):
    def test_margin_is_relative_to_expected_letter(self):
        scores = {'p_A': .1, 'p_B': .4, 'p_C': .49, 'greedy_next_token': 'C'}
        result = add_target_comparison(scores, 'Testland B')
        self.assertEqual(result['strongest_other_country_letter'], 'C')
        self.assertAlmostEqual(result['other_minus_expected_probability_points'], 9)
        self.assertFalse(result['conditional_letter_correct'])
        self.assertEqual(result['p_expected'], .4)

    def test_negative_margin_when_target_wins(self):
        result = add_target_comparison({'p_A': .8, 'p_B': .1, 'p_C': .09, 'greedy_next_token': 'A'}, 'Testland A')
        self.assertTrue(result['conditional_letter_correct'])
        self.assertAlmostEqual(result['other_minus_expected_probability_points'], -70)

    def test_non_country_token_does_not_count_as_correct(self):
        result = add_target_comparison({'p_A': .1, 'p_B': .1, 'p_C': .1, 'greedy_next_token': '<eos>'}, 'Testland C')
        self.assertFalse(result['conditional_letter_correct'])
        with self.assertRaises(ValueError):
            add_target_comparison({}, 'Unexpected label')


if __name__ == '__main__':
    unittest.main()
