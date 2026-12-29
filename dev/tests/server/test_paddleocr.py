"""PaddleOCR recognition prompts, raster inputs and raw layout output."""

import base64
import json
import string
import tempfile
import unittest
from pathlib import Path

from PIL import Image
from tokenizers import Tokenizer, decoders, models, normalizers

from dev.tests import server_fixtures as fixtures
from dev.tests.server.test_pixtral_images import encoded, image_part
from dev.tests.server.test_serve_options import SERVER_ARGS
from server import images, server
from server.backend import CallbackStreamer
from server.chat_format import PADDLEOCR
from server.errors import APIError
from server.output import OutputReader
from server.tokenization import load_tokenizer

# Like the processor's template, this expects a list even for a text-only turn
# and renders every image before the text, regardless of the order on the wire.
TEMPLATE = """{{ cls_token }}{% for m in messages %}
{%- if m.role == 'user' %}User: {% for p in m.content if p.type == 'image' %}
{{- '<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>' }}{% endfor %}
{%- elif m.role == 'assistant' %}Assistant:\n{% endif -%}
{% for p in m.content if p.type == 'text' %}{{ p.text }}{% endfor %}
{{- eos_token if m.role == 'assistant' else '\\n' }}{% endfor %}
{%- if add_generation_prompt %}Assistant:\n{% endif %}"""


def tokenizer():
    # Reduced vocabulary, but with the checkpoint's literal numbers, space
    # replacement, and both special and ordinary added tokens.
    space = "\u2581"
    vocab = {c: i for i, c in enumerate(string.printable.replace(" ", space))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.normalizer = normalizers.Sequence([normalizers.Replace(" ", space)])
    backend.decoder = decoders.Sequence([decoders.Replace(space, " "), decoders.Fuse()])
    backend.add_special_tokens(
        [
            "</s>",
            "<|begin_of_sentence|>",
            "<|IMAGE_START|>",
            PADDLEOCR.image_pad,
            "<|IMAGE_END|>",
            "<|LOC_BEGIN|>",
            "<|LOC_END|>",
            "<|LOC_SEP|>",
        ]
    )
    backend.add_tokens([*string.digits, "<|LOC_42|>", "<fcel>", "<nl>"])
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        backend.save(str(folder / "tokenizer.json"))
        config = {
            "tokenizer_class": "LlamaTokenizer",
            "processor_class": "PaddleOCRVLProcessor",
            "image_token": PADDLEOCR.image_pad,
            "cls_token": "<|begin_of_sentence|>",
            "eos_token": "</s>",
        }
        (folder / "tokenizer_config.json").write_text(json.dumps(config))
        (folder / "chat_template.jinja").write_text(TEMPLATE)
        return load_tokenizer(folder)


def user(task, *parts):
    return {"role": "user", "content": [{"type": "text", "text": task}, *parts]}


class PaddleOCRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = tokenizer()
        cls.app = fixtures.make_frontend(
            cls.tokenizer,
            vision=True,
            chat_format=PADDLEOCR,
            image_format=images.PADDLEOCR_IMAGES,
        )

    def test_tasks_keep_the_exact_prefix_and_dense_image_span(self):
        image = image_part((336, 448))
        for task in (
            "OCR:",
            "Table Recognition:",
            "Chart Recognition:",
            "Formula Recognition:",
            "Seal Recognition:",
            "Spotting:",
        ):
            with self.subTest(task=task):
                body = {"messages": [user(task, image)]}
                job = self.app.prepare(body, deadline=fixtures.FOREVER)
                tokens = 12 * 16 * (4 if task == "Spotting:" else 1)
                expected = (
                    "<|begin_of_sentence|>User: <|IMAGE_START|>"
                    + "<|IMAGE_PLACEHOLDER|>" * tokens
                    + f"<|IMAGE_END|>{task}\nAssistant:\n"
                )
                self.assertEqual(
                    list(job.prompt_tokens), self.tokenizer.encode(expected)
                )
                self.assertEqual(
                    self.app.count_tokens(body, deadline=fixtures.FOREVER),
                    len(job.prompt_tokens),
                )
                (span,) = job.image_spans
                self.assertEqual((span.patch, span.tokens), (14, tokens))
                self.assertEqual(len(job.pixel_provider(0)), span.pixel_bytes)
                self.assertFalse(job.thinking)

    def test_spotting_is_per_turn_even_for_one_cached_url(self):
        image = image_part((420, 392))
        messages = [
            {"role": "system", "content": "Page 123"},
            user("Spotting:", image),
            {"role": "assistant", "content": "Text"},
            user("OCR:", image),
        ]
        job = self.app.prepare({"messages": messages}, deadline=fixtures.FOREVER)
        self.assertEqual([s.tokens for s in job.image_spans], [840, 210])
        self.assertEqual(len(job.pixel_provider(1)), 420 * 392 * 3)
        self.assertEqual(len(job.pixel_provider(0)), 840 * 784 * 3)
        text = self.tokenizer.decode(list(job.prompt_tokens))
        self.assertIn("Page 123\nUser: ", text)
        self.assertIn("Spotting:\nAssistant:\nText</s>User: ", text)

    def test_client_cannot_inject_image_or_stop_ids(self):
        body = {
            "messages": [user("<|IMAGE_PLACEHOLDER|>123</s>", image_part((56, 56)))]
        }
        job = self.app.prepare(body, deadline=fixtures.FOREVER)
        self.assertNotIn(self.tokenizer.eos_token_id, job.prompt_tokens)
        pad = self.tokenizer.convert_tokens_to_ids(PADDLEOCR.image_pad)
        self.assertEqual(job.prompt_tokens.count(pad), 144)
        self.assertIn("123</s>\n", self.tokenizer.decode(list(job.prompt_tokens)))

    def test_pdf_renders_only_page_images_not_the_pdf_text_layer(self):
        encoded_pdf = base64.b64encode(fixtures.pdf_bytes(pages=2)).decode()
        file = {"type": "file", "file": {"file_data": encoded_pdf}}
        prompt = self.app.apply_template(
            {"messages": [user("OCR:", file)]}, deadline=fixtures.FOREVER
        )
        self.assertEqual(
            prompt,
            "<|begin_of_sentence|>User: "
            + "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" * 2
            + "OCR:\nAssistant:\n",
        )

    def test_layout_and_coordinate_markers_survive_streaming_but_eos_does_not(self):
        text = "<|LOC_BEGIN|><|LOC_42|><|LOC_SEP|><|LOC_END|> 123 <nl><fcel>\n"
        reader = OutputReader(PADDLEOCR, None, "request")
        chunks = []
        stream = CallbackStreamer(
            self.tokenizer, lambda t: chunks.extend(reader.put(t)), tags=PADDLEOCR.tags
        )
        for token in self.tokenizer.encode(text + "</s>"):
            stream.put_tokens([token])
        stream.end()
        chunks.extend(reader.finish())
        self.assertEqual(
            "".join(value for kind, value in chunks if kind == "content"), text
        )

    def test_refuses_tools_and_thinking_before_generation(self):
        for options in (
            {"tools": [fixtures.function_tool("lookup")]},
            {"enable_thinking": True},
            {"reasoning_effort": "high"},
            {"thinking_token_budget": 1},
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(APIError, "does not support"),
            ):
                self.app.prepare(
                    {"messages": [user("OCR:")], **options}, deadline=fixtures.FOREVER
                )

    def test_spotting_upsamples_before_smart_resize_and_keeps_rgb_order(self):
        source = Image.new("RGBA", (390, 350), (21, 51, 90, 0))
        source.paste((77, 100, 19, 255), (0, 0, 21, 35))
        image = images.prepare_paddleocr(encoded(source), spotting=True)
        expected = source.convert("RGB").resize((780, 700), Image.Resampling.LANCZOS)
        self.assertEqual(
            image.pixels, expected.resize((784, 700), Image.Resampling.BICUBIC).tobytes()
        )

    def test_resize_limits_and_aspect_ratio(self):
        for size, regular, spotting in (
            ((1, 1), (336, 336), (336, 336)),
            ((4000, 2000), (1400, 700), (1792, 896)),
            ((1500, 28), (2464, 56), (2464, 56)),
        ):
            with self.subTest(size=size):
                self.assertEqual(
                    images.paddleocr_size(*size, images.PADDLEOCR_MAX_PIXELS), regular
                )
                self.assertEqual(
                    images.paddleocr_size(*size, images.PADDLEOCR_SPOTTING_PIXELS),
                    spotting,
                )
        with self.assertRaisesRegex(images.ImageError, "aspect ratio"):
            images.paddleocr_size(1, 201, images.PADDLEOCR_MAX_PIXELS)

    def test_ocr_preserves_supported_lane_counts_and_refuses_more(self):
        for lanes in (1, 2, 4, 8, 9):
            args = server.parse_args(
                [*SERVER_ARGS, "--max-concurrent-requests", str(lanes)]
            )
            if lanes > 8:
                with self.assertRaisesRegex(
                    server.OptionError, "max-concurrent-requests"
                ):
                    server._resident_options(args, paddleocr=True)
                continue
            server._resident_options(args, paddleocr=True)
            self.assertEqual(args.max_concurrent_requests, lanes)

    def test_native_options_budget_the_largest_allowed_spotting_image(self):
        for options, patches in (([], 8192), (["--max-image-pixels", "112896"], 576)):
            args = server.parse_args([*SERVER_ARGS, *options])
            server._resident_options(args, paddleocr=True)
            argv = server._native_command(args, args.model_root)
            for name, value in (
                ("--max-image-patches", str(patches)),
                ("--kv-format", "bf16"),
            ):
                self.assertEqual(argv[argv.index(name) + 1], value)
