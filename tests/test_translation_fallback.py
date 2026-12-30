import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from app.pipeline import TranslationPipeline
from app.translation.llm import GemmaTranslator
from app.translation.ollama import _without_rejected_think
from app.translation.parsing import _extract_json_object


def context(messages):
    return [item["text"] for item in json.loads(messages[1]["content"].splitlines()[1])]


class TranslationFallbackTests(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.translator = GemmaTranslator(embedded=self.engine)

    def batches(self):
        return [context(call.args[0]) for call in self.engine.chat.call_args_list]

    def test_duplicates_cache_and_partial_response(self):
        self.translator._put_cached("c", "C")
        self.engine.chat.side_effect = ['{"0":" A ","9":"extra","1":"cut', '{"0":"B"}']
        for _ in range(2):
            self.assertEqual(self.translator.translate_batch([" a ", "", "b", "c", "a", " b "]),
                             ["A", "", "B", "C", "A", "B"])
        self.assertEqual(self.batches(), [["a", "b"], ["b"]])
        first, retry = self.engine.chat.call_args_list
        self.assertEqual(first.args[0][0], retry.args[0][0])
        self.assertTrue(all(call.kwargs["json_result"] for call in (first, retry)))

    def test_limits(self):
        def echo(messages, *, json_result, cancelled):
            return json.dumps(dict(enumerate(context(messages))))

        self.engine.chat.side_effect = echo
        texts = list(map(str, range(13))) + ["a" * 798, "b", "c" * 801, "z"]
        self.assertEqual(self.translator.translate_batch(texts), texts)
        self.assertEqual(self.batches(), [texts[:12], texts[12:14], ["b"], ["c" * 801], ["z"]])

    def test_prefix_and_duplicates(self):
        for suffix in ("}", ',"3":"cut'):
            self.assertEqual(_extract_json_object('{"0":"bad","1":"ok","0":"bad2","2":" "' + suffix),
                             {"1": "ok"})
        self.assertEqual(_extract_json_object(r'{"0":"a\"},\u0062","bad":oops,"1":"later"}'),
                         {"0": 'a"},b'})
        self.assertIsNone(_extract_json_object('<think>{"0":"hidden"}'))
        self.assertEqual(_extract_json_object('{"0":null,"1":1,"2":["x"],"3":"ok"}'), {"3": "ok"})
        self.assertEqual(_extract_json_object('{"0":"ok","1":"bad","1":"cut'), {"0": "ok"})

    def test_response_formats(self):
        self.assertEqual(_extract_json_object('[{"0":"안녕"}]'), {"0": "안녕"})
        for intro in ('설명 {0}', '설명 {"0":"sample"}'):
            for ending in ('}\n```', '}', ',"1":"잘'):
                raw = intro + '\n```json\n{"0":"안녕"' + ending
                self.assertEqual(_extract_json_object(raw), {"0": "안녕"})
        for value in ("<think> 태그 사용법", "```json {예시} ```"):
            self.assertEqual(_extract_json_object(json.dumps({"0": value})), {"0": value})
        self.assertEqual(_extract_json_object('{"0":null,"1":"정상","2":"잘'), {"1": "정상"})
        self.assertEqual(_extract_json_object('{"0":"ok","1":"bad","1"'), {"0": "ok"})
        self.assertIsNone(_extract_json_object('{"0":"bad",oops,"1":"later"}'))
        self.assertEqual(_extract_json_object('{"0":"ok","1":"cut\n```json\n{"2":"later"}'), {"0": "ok"})

    def test_unescaped_quotes_are_not_cached(self):
        self.engine.chat.side_effect = ['{"0": "그는 "안녕"이라고 말했다.", "1": "반가워"}', '{}', '{}']
        self.assertEqual(self.translator.translate_batch(["a", "b"]), ["a", "b"])
        self.assertFalse(self.translator._cache)
        self.assertEqual(self.batches(), [["a", "b"], ["a"], ["b"]])

    def test_retry_error_keeps_successes_and_continues_later_batches(self):
        self.engine.chat.side_effect = ['{"2":"C"}', '{"0":"A"}', httpx.ConnectError("offline"), '{"0":"M"}']
        texts = list("abcdefghijklm")
        self.assertEqual(self.translator.translate_batch(texts), list("AbCdefghijklM"))
        self.assertEqual(self.batches(), [texts[:12], ["a"], ["b"], ["m"]])
        self.assertCountEqual(self.translator._cache.values(), ["A", "C", "M"])

    def test_saver_batches_after_deduplication(self):
        pipeline = SimpleNamespace(translator=self.translator, low_vram=True)
        self.translator._put_cached("cached", "hit")
        texts = ["a", "cached", "b", "c", "d", " a ", "x" * 400, "e"]
        self.engine.chat.side_effect = ['{"1":"B","2":"C","3":"D"}', '{}', '{"0":"X"}', '{"0":"E"}']
        blocks = [SimpleNamespace(text=t) for t in texts]
        result, _ = TranslationPipeline._translate(pipeline, blocks, lambda: False)
        self.assertEqual(result, ["a", "hit", "B", "C", "D", "a", "X", "E"])
        self.assertEqual(self.batches(), [list("abcd"), ["a"], ["x" * 400], ["e"]])

    def test_late_success_is_discarded(self):
        for replies in (['{"0":"A"}'], ['{}', '{"0":"A"}']):
            self.engine.chat.reset_mock()
            self.engine.chat.side_effect = replies
            result = self.translator.translate_batch(["a"], cancelled=lambda: self.engine.chat.call_count == len(replies))
            self.assertEqual(result, ["a"])
            self.assertFalse(self.translator._cache)
            self.assertEqual(self.engine.chat.call_count, len(replies))

    def test_failed_retries_are_not_cached(self):
        self.engine.chat.side_effect = ['{"0":"x","0":"y","1":" "}', 'plain', '{"1":"wrong"}',
                                        '{"0":"A","1":"B"}']
        self.assertEqual(self.translator.translate_batch(["a", "b", "a"]), ["a", "b", "a"])
        self.assertEqual(self.translator.translate_batch(["a", "b"]), ["A", "B"])
        self.assertEqual(self.batches(), [["a", "b"], ["a"], ["b"], ["a", "b"]])

    def test_connection_error_stops_batch(self):
        with patch("app.translation.llm.request_chat", side_effect=httpx.ConnectError("offline")) as request:
            with self.assertRaises(RuntimeError):
                GemmaTranslator().translate_batch(["a", "b"])
            request.assert_called_once()

    def test_cancelled_frame_no_retry_or_overlay(self):
        for saver in (False, True):
            self.engine.chat.reset_mock()
            self.engine.chat.return_value = "{}"
            pipeline = SimpleNamespace(translator=self.translator, low_vram=saver)
            pipeline._translate = TranslationPipeline._translate.__get__(pipeline)
            job = SimpleNamespace(translations=[], timings={}, cancelled=lambda: self.engine.chat.called)
            blocks = [SimpleNamespace(text=str(i)) for i in range(14)]
            self.assertIsNone(TranslationPipeline._compose_text_overlay(pipeline, None, blocks, None, job))
            self.assertEqual(self.batches(), [[str(i) for i in range(4 if saver else 12)]])

    def test_cancel_before_ollama_compatibility_retry(self):
        retry = None

        def check_retry(response, body):
            nonlocal retry
            retry = _without_rejected_think(response, body)
            return retry

        with patch("app.translation.ollama.timed_request") as post, patch(
            "app.translation.ollama._without_rejected_think", side_effect=check_retry,
        ):
            post.return_value = httpx.Response(
                400, json={"error": 'unknown field "think"'}, request=httpx.Request("POST", "http://localhost/api/chat"),
            )
            self.assertEqual(GemmaTranslator().translate_batch(["a"], cancelled=lambda: retry is not None), ["a"])
            self.assertIsNotNone(retry)
            self.assertNotIn("think", retry)
            post.assert_awaited_once()

    def test_cancel_during_retry(self):
        self.engine.chat.return_value = "{}"
        texts = ["a", "b"]
        self.assertEqual(self.translator.translate_batch(texts, cancelled=lambda: True), texts)
        self.engine.chat.assert_not_called()
        self.assertEqual(self.translator.translate_batch(
            texts, cancelled=lambda: self.engine.chat.call_count == 2), texts)
        self.assertEqual(self.batches(), [texts, ["a"]])
