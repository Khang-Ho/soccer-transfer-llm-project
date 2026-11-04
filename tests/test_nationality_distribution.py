import unittest

from src.modeling.audit_nationality_distribution import audit_split, distribution


class DistributionTests(unittest.TestCase):
    def test_counts_preserve_missing_class(self):
        result = distribution(['Testland B','Testland C','Testland C'])
        self.assertEqual(result['counts'],{'Testland A':0,'Testland B':1,'Testland C':2})
        self.assertEqual(result['total'],3)
        self.assertAlmostEqual(sum(result['percentages'].values()),100)

    def test_record_count_differs_from_repeated_examples(self):
        records = [{'Player ID':1,'Country of Citizenship':'Testland B'},
                   {'Player ID':2,'Country of Citizenship':'Testland C'}]
        examples = [{'player_id':r['Player ID'],'mode':'context','structure':s,
                     'target_field':'Country of Citizenship','answer':r['Country of Citizenship']}
                    for r in records for s in ('tabular','flat')]
        result = audit_split(records,examples,[])
        self.assertEqual(result['unique_players']['total'],2)
        self.assertEqual(result['nationality_context_answers']['total'],4)
        self.assertEqual(result['constant_Testland_C_baseline']['all_nationality_context'],{'correct':2,'total':4})
        examples[0]['answer']='Testland A'
        with self.assertRaises(ValueError):
            audit_split(records,examples,[])


if __name__=='__main__':
    unittest.main()
