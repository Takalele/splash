import json
from pathlib import Path
from unittest.mock import Mock

from dev.tests.server.test_paddleocr import image_part, tokenizer, user
from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, Plan
from server.chat_format import PADDLEOCR
from server.doclayout import Region
from server.images import PADDLEOCR_IMAGES

TITLE = Region("doc_title", 0.9, ((5, 5), (110, 5), (110, 29), (5, 29)))
TEXT = Region("text", 0.8, ((5, 40), (120, 40), (120, 100), (5, 100)))
PHOTO = Region("image", 0.7, ((5, 120), (120, 120), (120, 200), (5, 200)))


class DocumentParsingTests(HarnessTestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tokenizer()
        cls.image = image_part((150, 210))

    def server(self, pages=None, texts=()):
        runtime = FakeRuntime(*(Plan([self.tokenizer.encode(t)]) for t in texts))
        harness = self.harness(
            runtime,
            tokenizer=self.tokenizer,
            chat_format=PADDLEOCR,
            image_format=PADDLEOCR_IMAGES,
            doc_layout=Path("layout") if pages is not None else None,
            max_context=4096,
            lanes=1,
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
