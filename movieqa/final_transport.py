"""Bounded cross-room concurrency, preserving turn order within each room."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
from threading import RLock
import time
from .transport import Agent, send_response

LOG = logging.getLogger(__name__)


class RoomScheduler:
    def __init__(self, handler, workers=2, max_pending=128):
        self.handler = handler
        self.lock = RLock()
        self.queues = {}
        self.pending = 0
        self.max_pending = max_pending
        self.pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="final-room"
        )

    def submit(self, message, room):
        key = str(room.room_id)
        with self.lock:
            if self.pending >= self.max_pending:
                return False
            new = key not in self.queues
            self.queues.setdefault(key, deque()).append(
                (message, room, time.monotonic())
            )
            self.pending += 1
            if new:
                self.pool.submit(self._drain, key)
        return True

    def _drain(self, key):
        while True:
            with self.lock:
                queue = self.queues.get(key)
                if not queue:
                    self.queues.pop(key, None)
                    return
                args = queue.popleft()
            try:
                self.handler(*args)
            except Exception as exc:
                LOG.error("Room worker recovered from %s", type(exc).__name__)
            finally:
                with self.lock:
                    self.pending -= 1

    def close(self):
        self.pool.shutdown(wait=True)


class FinalAgent(Agent):
    def __init__(self, *args, **kwargs):
        self.trace_lock = RLock()
        self.scheduler = RoomScheduler(self.process_message, workers=2)
        super().__init__(*args, **kwargs)

    def on_new_message(self, message, room):
        if not self.scheduler.submit(message, room):
            LOG.warning(
                "Pending message capacity reached in room %s", str(room.room_id)
            )
            send_response(
                room,
                "I am handling several conversations. Please try again in a moment.",
            )

    def process_message(self, message, room, received):
        started = time.monotonic()
        try:
            answer = self.qa.answer(message, session_id=str(room.room_id))
        except Exception as exc:
            LOG.error("Question failed (%s)", type(exc).__name__)
            answer = "I could not finish that answer. Could you rephrase the movie or AI ethics question?"
        finished = time.monotonic()
        delivered = send_response(room, answer)
        trace = os.environ.get("MOVIEQA_TRACE_FILE")
        if trace:
            with self.trace_lock:
                try:
                    with Path(trace).open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "time": time.time(),
                                    "room": str(room.room_id),
                                    "user": message,
                                    "answer": answer,
                                    "queue_seconds": started - received,
                                    "processing_seconds": finished - started,
                                    "delivered": delivered,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                except OSError:
                    LOG.warning("Could not write dialogue trace")
        LOG.info(
            "Final reply queue=%.2fs processing=%.2fs delivered=%s",
            started - received,
            finished - started,
            delivered,
        )

    def listen(self):
        try:
            super().listen()
        finally:
            self.scheduler.close()
