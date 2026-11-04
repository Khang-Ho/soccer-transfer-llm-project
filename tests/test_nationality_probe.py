import csv
import io
import unittest

from src.modeling.probe_nationality import change_nationality


class NationalityProbeTests(unittest.TestCase):
    def test_only_nationality_cell_changes(self):
        prompt = 'Player ID,Country of Citizenship,Height (cm)\n123,Testland C,177\n\nplayer_id=123|field=country_of_citizenship|answer='
        for value in ('Testland A','Testland B','Testland C'):
            result = change_nationality(prompt,value)
            self.assertEqual(result,prompt.replace('Testland C',value))
            self.assertEqual(len(result),len(prompt))
            cells = list(csv.reader(io.StringIO(result)))
            self.assertEqual(cells[1],['123',value,'177'])
        self.assertEqual(change_nationality(prompt,'Testland C'),prompt)

    def test_refuses_uncontrolled_edits(self):
        with self.assertRaises(ValueError):
            change_nationality('unused','Different country')
        with self.assertRaises(ValueError):
            change_nationality('Player ID,Country of Citizenship\n"123",Testland C\n','Testland A')


if __name__=='__main__':
    unittest.main()
