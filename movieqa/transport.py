"""Speakeasy delivery with lossless, ordered multipart responses."""

from __future__ import annotations

import logging
import time
import os
import json
from pathlib import Path
from threading import RLock

LOG = logging.getLogger(__name__)
# A conservative UTF-8 payload budget, including multipart framing. The browser
# advertises 2000 input characters; bytes also account for multibyte names.
MESSAGE_BYTES = 1800


def response_parts(text: str, max_bytes: int = MESSAGE_BYTES) -> list[str]:
    """Frame long replies without losing a character or truncating the result.

    Joining the bodies between the numbered frames reconstructs the original
    response exactly. End markers preserve whitespace even if a server trims
    whitespace at the boundaries of an entire message.
    """
    if max_bytes < 128:
        raise ValueError("The message budget must be at least 128 bytes.")
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]
    width = len(str(len(text)))  # At most one part per Unicode code point.
    overhead = len(
        f'[Part {"9" * width}/{"9" * width}]\n\n[/Part {"9" * width}/{"9" * width}]'.encode()
    )
    budget = max_bytes - overhead
    chunks = []
    start = 0
    while start < len(text):
        end, size = start, 0
        while end < len(text):
            size_next = len(text[end].encode("utf-8"))
            if size + size_next > budget:
                break
            size += size_next
            end += 1
        # Prefer an answer boundary; exceptionally long individual names/literals
        # are still delivered in full through contiguous continuation bodies.
        boundary = text.rfind(" and ", start, end)
        if end < len(text) and boundary > start + (end - start) // 2:
            end = boundary + len(" and ")
        chunks.append(text[start:end])
        start = end
    total = len(chunks)
    return [
        f"[Part {i}/{total}]\n{chunk}\n[/Part {i}/{total}]"
        for i, chunk in enumerate(chunks, 1)
    ]


def send_response(room, text: str) -> bool:
    parts = response_parts(text)
    for number, part in enumerate(parts, 1):
        try:
            # The installed SDK enforces its per-room posting rate limit.
            room.post_messages(part)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            # Exception strings/tracebacks can contain authenticated request URLs.
            # Do not log them or automatically replay possibly accepted messages.
            LOG.error(
                "Reply delivery failed in room %s: delivered %d/%d parts; %s; HTTP %s",
                getattr(room, "room_id", "unknown"),
                number - 1,
                len(parts),
                type(exc).__name__,
                status,
            )
            return False
    LOG.info(
        "Reply delivered in room %s: %d parts; %d UTF-8 bytes",
        getattr(room, "room_id", "unknown"),
        len(parts),
        len(text.encode("utf-8")),
    )
    return True


class Agent:
    def __init__(self, qa, username, password, host="https://speakeasy.ifi.uzh.ch"):
        from speakeasypy import EventType, Speakeasy, get_logger

        self.qa = qa
        self._lock = RLock()
        sdk_logger = get_logger("speakeasy_bot")
        sdk_logger.setLevel(logging.WARNING)  # The SDK logs its login token at INFO.
        self.speakeasy = Speakeasy(
            host=host, username=username, password=password, logger=sdk_logger
        )
        self.speakeasy.login()
        self.speakeasy.register_callback(self.on_new_message, EventType.MESSAGE)

    def on_new_message(self, message, room):
        # Keep each answer and all its parts together, including concurrent SDK
        # callbacks. This also protects RDFLib's query parser/store.
        received = time.monotonic()
        with self._lock:
            processing = time.monotonic()
            try:
                response = (
                    self.qa.answer(message, session_id=str(room.room_id))
                    if hasattr(self.qa, "recommendations")
                    else self.qa.answer(message)
                )
            except Exception:
                LOG.error(
                    "Question processing failed in room %s",
                    getattr(room, "room_id", "unknown"),
                )
                response = "Sorry, I could not process that message. Could you rephrase the movie question or preference?"
            answered = time.monotonic()
            delivered = send_response(room, response)
            trace = os.environ.get("MOVIEQA_TRACE_FILE")
            if trace:
                try:
                    with Path(trace).open("a", encoding="utf-8") as stream:
                        stream.write(
                            json.dumps(
                                {
                                    "time": time.time(),
                                    "room": str(room.room_id),
                                    "user": message,
                                    "answer": response,
                                    "processing_seconds": answered - processing,
                                    "delivered": delivered,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                except OSError:
                    LOG.warning("Could not write optional dialogue trace")
            LOG.info(
                "Reply timing: queue=%.3fs processing=%.3fs delivery=%.3fs",
                processing - received,
                answered - processing,
                time.monotonic() - answered,
            )

    def listen(self):
        self.speakeasy.start_listening()
