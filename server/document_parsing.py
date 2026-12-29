"""Run page layout once, then independent native recognition jobs in reading order."""

import json
import threading
from collections import deque
from contextlib import closing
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


def _acquire(slot, check):
    while not slot.acquire(timeout=min(0.1, check())):
        pass


def _submit(exchange, body, deadline, flags, task, crop, remaining):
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
    return job


class DocumentParser:
    def __init__(self, directory, lanes):
        self.path = directory / "inference.onnx"
        self.detector = None
        self.detection = threading.Lock()
        # At most one decoded page per admitted document. Region slots are
        # shared across documents, not a separate window of `lanes` for each.
        self.documents = threading.BoundedSemaphore(lanes)
        self.regions = threading.BoundedSemaphore(lanes)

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

    def _pages(self, urls, check):
        for index, url in enumerate(urls, 1):
            check()
            try:
                image = images.document_image(url)
            except images.ImageError as error:
                raise APIError(400, str(error)) from error
            with closing(image):
                _acquire(self.detection, check)
                try:
                    regions = self._detect(image)
                finally:
                    self.detection.release()
                check()
                yield index, image, regions

    def _recognize(self, exchange, blocks, submit, result, budget, check, write, idle):
        from .document_regions import markdown

        # Only the HTTP handler touches the client. The backend runs all
        # submitted jobs asynchronously; collect them in reading order.
        pending = deque()
        separator = ""
        more = True
        failure = None
        try:
            while more or pending:
                if pending and pending[0] is None:
                    pending.popleft()
                    write("\n\n---\n\n")
                    separator = ""
                    continue
                remaining = budget - result.completion_tokens
                if pending and not remaining:
                    result.reason = "length"
                    return
                # Never wait for another lane while holding one: every other
                # document may be trying to fill its own window, too.
                if more and (not pending or self.regions.acquire(blocking=False)):
                    reserved = bool(pending)
                    try:
                        block = next(blocks)
                        if block is None:
                            pending.append(None)
                            continue
                        if not remaining:
                            result.reason = "length"
                            return
                        # With no jobs in flight, detect the page before taking
                        # a lane. Empty pages and end-of-input need no lane.
                        if not reserved:
                            _acquire(self.regions, check)
                            reserved = True
                        pending.append(submit(*block, remaining))
                        reserved = False  # The pending job now owns the slot.
                    except StopIteration:
                        more = False
                    except (APIError, ValueError, RuntimeError) as error:
                        # A later page failed. Earlier blocks still stream, or
                        # may end the document before it reaches that page.
                        failure = error
                        more = False
                    finally:
                        if reserved:
                            self.regions.release()
                    continue

                label, job = pending[0]
                reply = exchange.collect(job, on_idle=idle)
                pending.popleft()
                self.regions.release()
                result.prompt_tokens += reply.result.prompt_tokens
                count = reply.result.completion_tokens
                content = reply.content
                if count > remaining:
                    # Paddle returns plain text. Cut before the first excess
                    # token, not at a character count or after Markdown escaping.
                    content = content[: reply.result.text_starts[remaining]]
                    count = remaining
                    result.reason = "length"
                result.completion_tokens += count
                text = markdown(label, content)
                if text:
                    write(separator + text)
                    separator = "\n\n"
                if result.reason == "length" or reply.result.reason == "length":
                    result.reason = "length"
                    return
            if failure is not None:
                raise failure
        finally:
            # The exchange remembers only its last submit. Also cancel every
            # other outstanding region on disconnect, failure or budget cutoff.
            for entry in pending:
                if entry is not None:
                    exchange.app.backend.cancel(entry[1])
                    self.regions.release()

    def parse(self, exchange, body, deadline, flags, task, write, idle):
        def check():
            if exchange.client_disconnected():
                raise ConnectionResetError
            return remaining_request_time(deadline)

        def blocks():
            from .document_regions import task_for

            for index, image, regions in pages:
                if index > 1:
                    yield None  # Page break, even if the page has no text.
                for region in regions:
                    prompt = task_for(region.label)
                    if prompt is None:
                        continue
                    check()
                    yield image, region, prompt

        def submit(image, region, prompt, remaining):
            from .document_regions import crop_region

            with closing(crop_region(image, region)) as crop:
                job = _submit(exchange, body, deadline, flags, prompt, crop, remaining)
            return region.label, job

        _acquire(self.documents, check)
        try:
            urls, budget = exchange.app.document_pages(body, deadline)
            result = DocumentResult()
            with closing(self._pages(urls, check)) as pages:
                if task == "Layout:":
                    layout = [_layout_page(*page) for page in pages]
                    write(
                        json.dumps(
                            {"pages": layout}, separators=(",", ":"), allow_nan=False
                        )
                    )
                else:
                    self._recognize(
                        exchange, blocks(), submit, result, budget, check, write, idle
                    )
            return result
        finally:
            self.documents.release()
