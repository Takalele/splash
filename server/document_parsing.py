"""Run page layout once, then independent native recognition jobs in reading order."""

import json
import threading
from dataclasses import dataclass

from . import images
from .chat_messages import TEXT_PARTS
from .errors import APIError, remaining_request_time


def document_task(body):
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "user":
        return None
    text = last.get("content")
    if isinstance(text, list):
        parts = [
            p.get("text")
            for p in text
            if isinstance(p, dict) and p.get("type") in TEXT_PARTS
        ]
        if len(parts) != 1:
            return None
        text = parts[0]
    if isinstance(text, str) and text.strip() in ("Document:", "Layout:"):
        return text.strip()
    return None


@dataclass
class DocumentResult:
    reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def usage(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


def _layout_page(index, image, regions):
    return {
        "page": index,
        "width": image.width,
        "height": image.height,
        "regions": [
            {"order": order, "label": r.label, "score": r.score, "quad": r.quad}
            for order, r in enumerate(regions, 1)
        ],
    }


def _recognize(exchange, body, deadline, flags, task, crop, remaining, idle):
    content = [
        {"type": "image_url", "image_url": {"url": images.png_url(crop)}},
        {"type": "text", "text": task},
    ]
    request = {
        **body,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": remaining,
    }
    job = exchange.app.prepare(request, deadline=deadline, flags=flags)
    exchange.submit(job)
    return exchange.collect(job, on_idle=idle)


class DocumentParser:
    def __init__(self, directory):
        self.path = directory / "inference.onnx"
        self.detector = None
        # Keep at most one full-resolution source page alive across requests.
        self.slot = threading.Lock()

    def _detect(self, image):
        if self.detector is None:
            from .doclayout import DocLayout

            try:
                self.detector = DocLayout(self.path)
            except (OSError, ValueError, RuntimeError) as error:
                raise APIError(
                    503, "cannot load PP-DocLayoutV4", "layout_unavailable"
                ) from error
        return self.detector.detect(image)

    def parse(self, exchange, body, deadline, flags, task, write, idle):
        def check():
            if exchange.client_disconnected():
                raise ConnectionResetError
            return remaining_request_time(deadline)

        while not self.slot.acquire(timeout=min(0.25, check())):
            pass
        try:
            urls, budget = exchange.app.document_pages(body, deadline)
            result = DocumentResult()
            pages = []
            for index, url in enumerate(urls, 1):
                check()
                try:
                    image = images.document_image(url)
                except images.ImageError as error:
                    raise APIError(400, str(error)) from error
                with image:
                    regions = self._detect(image)
                    check()
                    if task == "Layout:":
                        pages.append(_layout_page(index, image, regions))
                        continue
                    if index > 1:
                        write("\n\n---\n\n")
                    from .document_regions import crop_region, markdown, task_for

                    separator = ""
                    for region in regions:
                        prompt = task_for(region.label)
                        if prompt is None:
                            continue
                        check()
                        remaining = budget - result.completion_tokens
                        if remaining <= 0:
                            result.reason = "length"
                            return result
                        with crop_region(image, region) as crop:
                            reply = _recognize(
                                exchange,
                                body,
                                deadline,
                                flags,
                                prompt,
                                crop,
                                remaining,
                                idle,
                            )
                        result.prompt_tokens += reply.result.prompt_tokens
                        result.completion_tokens += reply.result.completion_tokens
                        text = markdown(region.label, reply.content)
                        if text:
                            write(separator + text)
                            separator = "\n\n"
                        if reply.result.reason == "length":
                            result.reason = "length"
                            return result
            if pages:
                write(
                    json.dumps({"pages": pages}, separators=(",", ":"), allow_nan=False)
                )
            return result
        finally:
            self.slot.release()
