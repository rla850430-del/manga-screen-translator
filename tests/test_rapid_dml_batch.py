import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np

from app.ocr.rapid import RapidOCREngine, _DmlRecSession


class Session:
    def __init__(self, fail_at=None, mismatch_at=None):
        self.calls = []
        self.fail_at = fail_at
        self.mismatch_at = mismatch_at
        self._model_path = "fake"

    def get_providers(self):
        return ["DmlExecutionProvider"]

    def disable_fallback(self):
        pass

    def run(self, names, feed):
        images = feed["x"]
        self.calls.append(images.shape)
        if len(self.calls) == self.fail_at:
            raise RuntimeError("GPU failure")
        scores = images[:, 0, 0, 0].astype(np.float32) + 1
        if len(self.calls) == self.mismatch_at:
            scores = scores[:-1]
        return [images[:, 0, 0, :], scores]


class DocumentBatchTests(unittest.TestCase):
    def check_batch(self, width, sizes):
        images = np.broadcast_to(np.arange(6)[:, None, None, None], (6, 3, 48, width))
        gpu = Session()
        actual = _DmlRecSession(gpu).run(None, {"x": images})
        self.assertEqual(gpu.calls, [(size, 3, 48, width) for size in sizes])
        for result, expected in zip(actual, Session().run(None, {"x": images}), strict=True):
            self.assertEqual(result.dtype, expected.dtype)
            np.testing.assert_array_equal(result, expected)

    def test_short(self):
        self.check_batch(160, [6])

    def test_long(self):
        self.check_batch(2489, [4, 2])

    @patch("app.ocr.rapid._DML_REC_MAX_PIXELS", 100_000)
    def test_oversized_row(self):
        self.check_batch(2489, [1] * 6)

    def test_document_prepare_wraps_recognition_only(self):
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine._comic_crops = False
        rec, det = SimpleNamespace(session=Session()), SimpleNamespace(session=Session())
        engine._engine = SimpleNamespace(
            _load_rec_model=lambda: SimpleNamespace(session=rec),
            _load_det_model=lambda: SimpleNamespace(session=det),
        )
        rec_gpu, det_gpu = Session(), Session()
        with patch("app.ocr.rapid.directml_device_id", return_value=0), patch(
            "onnxruntime.InferenceSession", side_effect=[rec_gpu, det_gpu]
        ):
            engine.prepare_gpu()
        sessions = {id(wrapper): gpu for wrapper, _, gpu in engine._general_sessions}
        self.assertIsInstance(sessions[id(rec)], _DmlRecSession)
        self.assertIs(sessions[id(rec)]._session, rec_gpu)
        self.assertEqual(sessions[id(rec)].get_providers(), ["DmlExecutionProvider"])
        self.assertIs(sessions[id(det)], det_gpu)

    def test_middle_failure_retries_entire_image_on_cpu(self):
        self.check_retry(fail_at=2)

    def test_wrong_output_batch_retries_entire_image_on_cpu(self):
        self.check_retry(mismatch_at=2)

    @patch("app.ocr.rapid._DML_REC_MAX_PIXELS", 2)
    def check_retry(self, **failure):
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.directml_lost = False
        rec, det = SimpleNamespace(session=Session()), SimpleNamespace(session=Session())
        cpu_rec, cpu_det = rec.session, det.session
        engine._general_sessions = [
            (det, cpu_det, Session()), (rec, cpu_rec, _DmlRecSession(Session(**failure)))
        ]
        det_gpu = ref(engine._general_sessions[0][2])
        rec_gpu = ref(engine._general_sessions[1][2]._session)
        rec_calls = rec_gpu().calls
        det_calls = det_gpu().calls

        def recognize(image, **kwargs):
            if rec.session is cpu_rec:
                self.assertIsNone(rec_gpu())
                self.assertIsNone(det_gpu())
            det.session.run(None, {"x": image})
            return rec.session.run(None, {"x": image})

        engine._engine = recognize
        image = np.arange(6).reshape(6, 1, 1, 1)
        result = engine._recognize_general_image(image)
        self.assertEqual(rec_calls, [(2, 1, 1, 1)] * 2)
        self.assertEqual(det_calls, [image.shape])
        self.assertEqual(cpu_rec.calls, [image.shape])
        self.assertEqual(cpu_det.calls, [image.shape])
        np.testing.assert_array_equal(result[0].ravel(), np.arange(6))
        self.assertTrue(engine.directml_lost)
        self.assertFalse(engine.general_gpu_active)
        self.assertIs(rec.session, cpu_rec)
        self.assertIs(det.session, cpu_det)


class ComicBatchTests(unittest.TestCase):
    def setUp(self):
        self.engine = RapidOCREngine.__new__(RapidOCREngine)
        self.engine._comic_crops = True
        self.engine.comic_timings = dict(ocr_gpu=0, ocr_cpu=0, ocr_gpu_blocks=0, ocr_cpu_blocks=0)
        self.cpu, self.gpu = Session(), Session()
        self.wrapper = SimpleNamespace(session=self.cpu)
        model = SimpleNamespace(session=self.wrapper)
        rapid = Mock(text_rec=model)
        rapid._load_rec_model.return_value = model
        self.engine._engine = rapid

        def recognize(crops):
            images = np.stack(crops).transpose(0, 3, 1, 2)
            rows, _ = self.wrapper.session.run(None, {"x": images})
            return SimpleNamespace(txts=[f"line{row[0]}" for row in rows], scores=[1.] * len(rows))

        rapid.recognize_txt.side_effect = recognize
        with patch("app.ocr.rapid.directml_device_id", return_value=0), patch(
            "onnxruntime.InferenceSession", return_value=self.gpu
        ):
            self.engine.prepare_gpu()
        self.assertIsInstance(self.engine._comic_sessions[1], _DmlRecSession)
        self.assertEqual(self.gpu.calls, [(6, 3, 48, 160)])
        self.assertIs(self.wrapper.session, self.cpu)

    def run_comic(self, width):
        image = np.repeat(np.arange(6, dtype=np.uint8), 48)[:, None, None]
        image = np.broadcast_to(image, (288, width, 3))
        blocks = []
        for y in range(0, 288, 48):
            line = np.array([[3, y + 3], [width - 3, y + 45]])
            blocks.append(SimpleNamespace(vertical=False, lines=[line], xyxy=(0, y, width, y + 48)))
        result = self.engine.recognize_blocks(image, blocks)
        self.assertIs(self.wrapper.session, self.cpu)
        return [block.text for block in result]

    def test_long_comic_preserves_order(self):
        for width, sizes in ((1974, [5, 1]), (2445, [4, 2])):
            self.assertEqual(self.run_comic(width), [f"line{i}" for i in range(6)])
            self.assertEqual(self.gpu.calls[-2:], [(n, 3, 48, width) for n in sizes])
        self.engine._engine.assert_not_called()
        self.assertEqual(self.engine.comic_timings["ocr_gpu_blocks"], 12)
        self.assertFalse(self.engine.directml_lost)

    def test_second_chunk_failure_retries_all_blocks_on_cpu(self):
        self.gpu.fail_at = 3

        def cpu_recognize(image, **kwargs):
            self.assertIs(self.wrapper.session, self.cpu)
            return SimpleNamespace(txts=["cpu"])

        self.engine._engine.side_effect = cpu_recognize
        self.assertEqual(self.run_comic(2445), ["cpu"] * 6)
        self.assertEqual(self.gpu.calls[1:], [(4, 3, 48, 2445), (2, 3, 48, 2445)])
        self.assertTrue(self.engine.directml_lost)
        self.assertFalse(self.engine.comic_gpu_active)
        self.assertEqual(self.engine.comic_timings["ocr_cpu_blocks"], 6)
        self.assertEqual(self.engine.comic_timings["ocr_gpu_blocks"], 0)
