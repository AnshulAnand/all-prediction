"""Separate interface validation; excluded from academic ML verification."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import unittest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from src import config
from src.app_support import load_dashboard,create_hierarchical_runtime,hierarchical_signature
from src.experiment_artifacts import SELECTION_PATH


class HierarchicalApplicationTests(unittest.TestCase):
    def test_saved_statistics_and_concurrent_requests(self):
        data=load_dashboard()['hierarchical']
        self.assertEqual(data['subtype']['test_images'],414)
        self.assertEqual(data['hierarchy']['test_images'],489)
        self.assertEqual(data['hierarchy']['stage2_invocations'],419)
        self.assertTrue({'Correct Benign','Correct Early','Correct Pre','Correct Pro'}.issubset(data['examples']))
        runtime=create_hierarchical_runtime(SELECTION_PATH)
        runtime.engine.ensure_subtype()
        state=[{k:v.clone() for k,v in m.state_dict().items()} for m in [runtime.engine.binary_model,runtime.engine.subtype_model]]
        cases=[data['examples'][f'Correct {name}'] for name in ['Benign','Early','Pre','Pro']]
        def analyze(case):return runtime.analyze(case['path'],subtype_target='Pre')
        with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(analyze,cases))
        for case,(result,png) in zip(cases,results):
            self.assertEqual(result['final']['predicted_class'],case['actual_class'])
            self.assertEqual(result['subtype']['executed'],case['actual_class']!='Benign')
            if result['subtype']['executed']:self.assertEqual(result['subtype']['explained_class'],'Pre')
            with Image.open(BytesIO(png)) as image:self.assertEqual(image.format,'PNG')
        for model,before in zip([runtime.engine.binary_model,runtime.engine.subtype_model],state):
            self.assertEqual(len(model.features[8]._forward_hooks),0)
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in model.state_dict().items()))

    def test_interface_mode_targets_stale_results_and_missing_selection(self):
        app=AppTest.from_file(str(config.PROJECT_ROOT/'app/streamlit_app.py'),default_timeout=90).run()
        self.assertFalse(app.exception)
        app.radio(key='analysis_mode').set_value('Hierarchical subtypes').run()
        app.radio(key='hier_source').set_value('Held-out example').run()
        for name in ['Benign','Early','Pre','Pro']:
            app.selectbox(key='hier_example').set_value(f'Correct {name}').run()
            self.assertNotIn('hier_analysis_result',app.session_state)
            app.button(key='hier_analyze').click().run()
            self.assertFalse(app.exception)
            result,_=app.session_state['hier_analysis_result']
            self.assertEqual(result['final']['predicted_class'],name)
        app.selectbox(key='hier_subtype_target').set_value('Early').run()
        self.assertNotIn('hier_analysis_result',app.session_state)
        app.button(key='hier_analyze').click().run()
        self.assertEqual(app.session_state['hier_analysis_result'][0]['subtype']['explained_class'],'Early')
        app.text_input(key='hier_selection').set_value('missing_selection.json').run()
        app.button(key='hier_analyze').click().run()
        self.assertNotIn('hier_analysis_result',app.session_state)
        self.assertTrue(any('could not be completed' in error.value for error in app.error))
        self.assertFalse(app.exception)


if __name__=='__main__':unittest.main()
