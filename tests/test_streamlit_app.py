"""AppTest plus real serialized/concurrent inference and upload/data adapters."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from src import config
from src.app_support import create_runtime, load_dashboard, open_upload, MAX_UPLOAD_BYTES


class ApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dashboard()

    def test_dashboard_matches_actual_artifacts(self):
        self.assertEqual(len(self.data["splits"]), 3256)
        self.assertEqual(self.data["splits"].split.value_counts().to_dict(), {"train":2279,"test":489,"val":488})
        self.assertEqual(len(self.data["examples"]), 4)
        for row, relative in zip(self.data["models"], ("outputs/metrics/test_metrics.json", "outputs/custom_cnn/test_metrics.json")):
            metrics = json.loads((config.PROJECT_ROOT / relative).read_text())
            self.assertEqual(row["accuracy"], metrics["accuracy"])
            self.assertEqual(row["confusion_matrix"], metrics["confusion_matrix"])
            (tn,fp),(fn,tp)=metrics["confusion_matrix"]
            self.assertEqual(row["specificity"],tn/(tn+fp))

    def test_missing_artifacts_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            data = load_dashboard(Path(directory))
            self.assertTrue(data["splits"].empty)
            self.assertEqual(data["models"], [])
            self.assertTrue(data["warnings"])
            with self.assertRaises(FileNotFoundError):
                create_runtime(Path(directory)/"missing.pth")

    def test_upload_validation_and_actual_benign_all_uploads(self):
        for title in ("Correct Benign", "Correct ALL"):
            case=self.data["examples"][title]
            path=Path(case["path"])
            image=open_upload(path.read_bytes(),path.name)
            self.assertEqual(image.mode,"RGB")
        for content,name in [(b"broken","image.png"),(b"","empty.png"),(b"bad","x.exe"),(b"x"*(MAX_UPLOAD_BYTES+1),"huge.png")]:
            with self.assertRaises(ValueError):open_upload(content,name)

    def test_app_missing_checkpoint_and_example_are_actionable(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(config,"MODEL_PATH",Path(directory)/"missing.pth"):
                at=AppTest.from_file(str(config.PROJECT_ROOT/"app/streamlit_app.py"),default_timeout=45).run()
                self.assertFalse(at.exception)
                self.assertTrue(any("checkpoint is missing" in error.value for error in at.error))
                self.assertTrue(at.button[0].disabled)
        data=load_dashboard()
        title=next(iter(data["examples"]))
        data["examples"][title]["path"]="missing_example.jpg"
        with patch("src.app_support.load_dashboard",return_value=data):
            at=AppTest.from_file(str(config.PROJECT_ROOT/"app/streamlit_app.py"),default_timeout=45).run()
            at.radio(key="source").set_value("Held-out example").run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Example image unavailable" in error.value for error in at.error))
            self.assertTrue(at.button[0].disabled)

    def test_real_concurrent_repeated_requests_and_download(self):
        runtime=create_runtime()
        state={k:v.clone() for k,v in runtime.model.state_dict().items()}
        cases=[self.data["examples"][name] for name in ("Correct Benign","Correct ALL")]
        jobs=[(cases[0],None),(cases[1],None),(cases[0],"ALL"),(cases[1],"Benign")]
        def analyze(job):
            case,target=job
            path=Path(case["path"])
            upload=open_upload(path.read_bytes(),path.name)
            return runtime.analyze(upload,target)  # uploaded files carry no truth label
        with ThreadPoolExecutor(max_workers=4) as pool:
            results=list(pool.map(analyze,jobs))
        for (case,target),(result,png) in zip(jobs,results):
            self.assertEqual(result["predicted_label"],case["predicted_label"])
            self.assertEqual(result["explained_class"],target or result["predicted_class"])
            with Image.open(BytesIO(png)) as image:
                self.assertEqual(image.format,"PNG")
                self.assertGreater(image.width,1000)
            self.assertTrue(np.isfinite(result["heatmap"]).all())
        self.assertEqual(len(runtime.model.features[8]._forward_hooks),0)
        for name,value in runtime.model.state_dict().items():
            self.assertTrue(value.equal(state[name]),name)

    def test_app_real_example_selection_repeated_target_and_statistics(self):
        at=AppTest.from_file(str(config.PROJECT_ROOT/"app/streamlit_app.py"),default_timeout=45).run()
        self.assertFalse(at.exception)
        self.assertEqual([tab.label for tab in at.tabs],["Image Analysis","Model Performance","About Project"])
        self.assertEqual(at.metric[0].value,"3,256")
        at.radio(key="source").set_value("Held-out example").run()
        for title,target in (("Correct Benign","Predicted class"),("Correct ALL","Benign"),("False positive","ALL"),("False negative","Predicted class")):
            at.selectbox(key="example").set_value(title)
            at.selectbox(key="target").set_value(target)
            at.run()
            self.assertFalse(at.exception)
            # A changed input/target must not keep another image's prior result.
            self.assertNotIn("analysis_result",at.session_state)
            at.button[0].click().run()
            self.assertFalse(at.exception)
            result,png=at.session_state["analysis_result"]
            self.assertEqual(result["predicted_label"],self.data["examples"][title]["predicted_label"])
            self.assertEqual(result["explained_class"],result["predicted_class"] if target=="Predicted class" else target)
            self.assertTrue(png.startswith(b"\x89PNG"))
        at.button[0].click().run()
        self.assertFalse(at.exception)
        with patch("src.app_support.predict.load_model") as loader:
            # Existing checkpoint signature returns the previously cached resource.
            at.button[0].click().run()
            self.assertFalse(at.exception)
            loader.assert_not_called()


if __name__=="__main__":unittest.main()
