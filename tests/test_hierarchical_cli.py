"""Parser compatibility without loading models or writing prediction artifacts."""
from contextlib import redirect_stderr,redirect_stdout
from io import StringIO
from unittest.mock import patch
import unittest
import json
import main


class HierarchicalCLITests(unittest.TestCase):
    def test_invalid_new_flag_combinations(self):
        combinations=[['predict','--image','x.png','--selection','x.json'],
            ['compare','--resume'],['predict','--image','x.png','--evaluation-dir','x'],
            ['compare','--protocol','initial'],['predict','--image','x.png','--subtype-target-class','Pre'],
            ['predict','--image','x.png','--gradcam','--target-class','ALL','--binary-target-class','ALL']]
        for arguments in combinations:
            with self.subTest(arguments=arguments),patch('sys.argv',['main.py',*arguments]),redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:main.main()
                self.assertEqual(error.exception.code,2)

    def test_original_predict_preserves_json_schema(self):
        expected={'predicted_class':'Benign','predicted_label':0,'confidence':.9,
                  'probabilities':{'Benign':.9,'ALL':.1}}
        output=StringIO()
        with patch('sys.argv',['main.py','predict','--image','fixture.png']),patch('main.predict_image',return_value=expected) as predict,redirect_stdout(output):
            main.main()
        predict.assert_called_once()
        self.assertEqual(json.loads(output.getvalue()),expected)


if __name__=='__main__':unittest.main()
