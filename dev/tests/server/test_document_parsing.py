import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

from dev.tests.server.test_paddleocr import image_part, tokenizer, user
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, Plan
from server.chat_format import PADDLEOCR
from server.doclayout import Region
from server.errors import APIError
from server.images import PADDLEOCR_IMAGES

TITLE = Region("doc_title", 0.9, ((5, 5), (110, 5), (110, 29), (5, 29)))
TEXT = Region("text", 0.8, ((5, 40), (120, 40), (120, 100), (5, 100)))
PHOTO = Region("image", 0.7, ((5, 120), (120, 120), (120, 200), (5, 200)))


class DocumentParsingTests(HarnessTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tokenizer()
        cls.image = image_part((150, 210))

    def _plan(self, text, **options):
        return Plan([self.tokenizer.encode(text)], **options)

    def server(self, pages=None, texts=(), *, lanes=1):
        runtime = FakeRuntime(
            *(self._plan(t) if isinstance(t, str) else t for t in texts)
        )
        harness = self.harness(
            runtime,
            tokenizer=self.tokenizer,
            chat_format=PADDLEOCR,
            image_format=PADDLEOCR_IMAGES,
            doc_layout=Path("layout") if pages is not None else None,
            max_context=4096,
            lanes=lanes,
            queue_size=4 if lanes == 1 else lanes,
        )
        if pages is not None:
            harness.app.document_parser.detector = Mock(detect=Mock(side_effect=pages))
        return harness

    def test_layout_reports_original_pixels_and_empty_pages(self):
        h = self.server([[TEXT, PHOTO], []])
        answer = h.chat(messages=[user("Layout:", self.image, self.image)])
        pages = json.loads(answer["choices"][0]["message"]["content"])["pages"]
        self.assertEqual(pages[0]["regions"][1]["quad"][2], [120, 200])
        self.assertEqual(pages[0]["regions"][1]["order"], 2)
        self.assertEqual(
            pages[1], {"width": 150, "height": 210, "page": 2, "regions": []}
        )
        self.assertEqual(answer["usage"]["total_tokens"], 0)

    def test_stream_keeps_blocks_and_page_breaks_but_skips_photos_and_history(self):
        h = self.server([[TITLE, PHOTO, TEXT], [TEXT]], ["Title", "First", "Last"])
        events = h.chat(
            messages=[
                user("OCR:", self.image),
                {"role": "assistant", "content": "old"},
                user("Document:", self.image, self.image),
            ],
            stream=True,
            stream_options={"include_usage": True},
        )
        choices = [event["choices"][0] for event in events if event["choices"]]
        text = "".join(choice["delta"].get("content", "") for choice in choices)
        self.assertEqual(text, "# Title\n\nFirst\n\n---\n\nLast")
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 14)

    def test_out_of_order_regions_stream_in_order_across_empty_pages(self):
        first = self._plan("Title", block=True)
        second = self._plan("Body")
        last = self._plan("End")
        h = self.server(
            [[TITLE, PHOTO, TEXT], [], [TEXT]], [first, second, last], lanes=4
        )
        with ThreadPoolExecutor(1) as pool:
            request = pool.submit(
                h.chat,
                messages=[user("Document:", self.image, self.image, self.image)],
                stream=True,
                stream_options={"include_usage": True},
            )
            try:
                self.assertTrue(second.terminal.wait(1))
                self.assertTrue(last.terminal.wait(1))
            finally:
                first.release.set()
            events = request.result()
        chunks = [event["choices"][0] for event in events if event["choices"]]
        text = "".join(chunk["delta"].get("content", "") for chunk in chunks)
        self.assertEqual(text, "# Title\n\nBody\n\n---\n\n\n\n---\n\nEnd")
        self.assertEqual(chunks[-1]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 12)

    def test_documents_share_the_native_window(self):
        held = self._plan("Held", block=True)
        h = self.server([[TEXT], [TITLE, TEXT]], [held, "Other", "Page"], lanes=2)
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(h.chat, messages=[user("Document:", self.image)])
            try:
                self.assertTrue(held.started.wait(1))
                second = pool.submit(h.chat, messages=[user("Document:", self.image)])
                answer = second.result(timeout=1)
                self.assertEqual(
                    answer["choices"][0]["message"]["content"], "# Other\n\nPage"
                )
            finally:
                held.release.set()
            self.assertEqual(first.result()["choices"][0]["message"]["content"], "Held")

    def test_budget_cuts_at_token_boundaries_before_markdown_and_cancels_tail(self):
        tail = self._plan("Unused", block=True)
        h = self.server([[TITLE, TEXT, TEXT]], ["Hi", "<fcel>&XY", tail], lanes=4)
        answer = h.chat(
            messages=[user("Document:", self.image)], max_completion_tokens=4
        )
        choice = answer["choices"][0]
        self.assertEqual(choice["message"]["content"], "# Hi\n\n&lt;fcel&gt;&amp;")
        self.assertEqual(choice["finish_reason"], "length")
        prompt = sum(len(frame.prompt_tokens) for frame in h.frames[:2])
        self.assertEqual(
            answer["usage"],
            {
                "prompt_tokens": prompt,
                "completion_tokens": 4,
                "total_tokens": prompt + 4,
            },
        )
        self.assertTrue(tail.ended.wait(1))

    def test_disconnect_cancels_every_region(self):
        plans = [self._plan(text, block=True) for text in ("One", "Two")]
        h = self.server([[TITLE, TEXT]], plans, lanes=2)
        client = h.connection()
        try:
            client.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(
                    {"messages": [user("Document:", self.image)], "stream": True}
                ),
                {"Content-Type": "application/json"},
            )
            for plan in plans:
                self.assertTrue(plan.started.wait(1))
        finally:
            client.close()
        for plan in plans:
            self.assertTrue(plan.ended.wait(1))

    def test_failed_page_follows_earlier_streamed_blocks_without_a_page_break(self):
        h = self.server([[TEXT], APIError(400, "bad page")], ["Good"], lanes=2)
        events = h.chat(messages=[user("Document:", self.image, self.image)], stream=True)
        self.assertEqual(events[-1]["error"]["message"], "bad page")
        self.assertEqual(
            "".join(event["choices"][0]["delta"]["content"] for event in events[:-1]),
            "Good",
        )

    def test_deadline_cancels_the_window_before_stream_headers(self):
        plans = [self._plan(text, block=True) for text in ("One", "Two")]
        h = self.server([[TITLE, TEXT]], plans, lanes=2)
        answer = h.post(
            "/v1/chat/completions",
            {
                "messages": [user("Document:", self.image)],
                "stream": True,
                "timeout": 0.5,
            },
            504,
        )
        self.assertEqual(answer["error"]["code"], "request_timeout")
        for plan in plans:
            self.assertTrue(plan.ended.wait(1))

    def test_limit_stops_before_another_region_even_at_an_eos_boundary(self):
        h = self.server([[TITLE, TEXT]], ["Start", "unwanted"])
        answer = h.chat(messages=[user("Document:", self.image)], max_tokens=5)
        self.assertEqual(answer["choices"][0]["message"]["content"], "# Start")
        self.assertEqual(answer["choices"][0]["finish_reason"], "length")
        self.assertEqual(answer["usage"]["completion_tokens"], 5)

    def test_unconfigured_and_invalid_inputs_fail_before_recognition(self):
        missing = self.server()
        h = self.server([])
        for server, parts, expected in (
            (missing, [self.image], "--doc-layout"),
            (h, [], "images or PDF"),
            (h, [self.image] * 65, "images or PDF"),
            (
                h,
                [{"type": "image_url", "image_url": {"url": "https://example.org/a"}}],
                "data:",
            ),
        ):
            answer = server.post(
                "/v1/chat/completions", {"messages": [user("Document:", *parts)]}, 400
            )
            self.assertIn(expected, answer["error"]["message"])
