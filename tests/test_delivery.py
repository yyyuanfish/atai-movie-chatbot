"""Lossless transport boundaries, failure behavior, and serialized delivery."""

import re
from threading import Event, RLock, Thread

import pytest

from movieqa.transport import Agent, response_parts, send_response

FRAME = re.compile(r"^\[Part (\d+)/(\d+)\]\n([\s\S]*)\n\[/Part \1/\2\]$")


def reconstruct(parts):
    if len(parts) == 1 and not FRAME.fullmatch(parts[0]):
        return parts[0]
    bodies = []
    for number, part in enumerate(parts, 1):
        match = FRAME.fullmatch(part)
        assert match and int(match[1]) == number and int(match[2]) == len(parts)
        bodies.append(match[3])
    return "".join(bodies)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The factual answer is: A and B",
        "x" * 1800,
        "x" * 1801,
        "😀" * 450,
        "😀" * 451,
        "é漢😀" * 1000,
        "The factual answer is: " + " and ".join(f"Film {i}" for i in range(20000)),
        "  leading\n" + ("a and b\n\t" * 2000) + "\n trailing  ",
        "[Part 1/2]\nliteral content\n[/Part 1/2]" * 200,
    ],
)
@pytest.mark.parametrize("budget", [128, 1800, 2000])
def test_utf8_budget_and_exact_reconstruction(text, budget):
    parts = response_parts(text, budget)
    assert all(len(p.encode("utf-8")) <= budget for p in parts)
    assert reconstruct(parts) == text
    if len(text.encode("utf-8")) <= budget:
        assert parts == [text]


def test_invalid_budget_is_rejected():
    with pytest.raises(ValueError):
        response_parts("anything", 10)


def test_failure_does_not_claim_complete_or_leak_credentials(caplog):
    class Failure(Exception):
        response = type("Response", (), {"status_code": 400})()

    class Room:
        room_id = "fixture"
        sent = []

        def post_messages(self, text):
            if self.sent:
                raise Failure("https://example.test/?session=PRIVATE_TOKEN")
            self.sent.append(text)

    room = Room()
    assert send_response(room, "x" * 5000) is False
    assert len(room.sent) == 1
    assert "delivered 1/3 parts" in caplog.text
    assert "HTTP 400" in caplog.text and "PRIVATE_TOKEN" not in caplog.text


def test_concurrent_callbacks_do_not_interleave_parts():
    first_part, release = Event(), Event()

    class QA:
        def answer(self, text):
            return text * 4000

    class Room:
        room_id = "fixture"

        def __init__(self):
            self.sent = []

        def post_messages(self, text):
            self.sent.append(text)
            if len(self.sent) == 1:
                first_part.set()
                assert release.wait(5)

    agent = Agent.__new__(Agent)
    agent.qa, agent._lock = QA(), RLock()
    room = Room()
    a = Thread(target=agent.on_new_message, args=("A", room))
    b = Thread(target=agent.on_new_message, args=("B", room))
    a.start()
    assert first_part.wait(5)
    b.start()
    release.set()
    a.join(5)
    b.join(5)
    assert not a.is_alive() and not b.is_alive()
    length = len(response_parts("A" * 4000))
    assert reconstruct(room.sent[:length]) == "A" * 4000
    assert reconstruct(room.sent[length:]) == "B" * 4000
