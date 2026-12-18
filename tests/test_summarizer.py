from pathlib import Path

import pytest

from summarizer import OUTPUT_TOKEN_BUDGET, context_size, ensure_local, notes_dir


@pytest.mark.parametrize(
    "host",
    [
        "http://localhost:11434",
        "127.0.0.1:11434",
        "http://127.0.0.2:11434",
        "http://[::1]:11434",
    ],
)
def test_loopback_hosts_are_accepted(host):
    assert ensure_local(host).startswith("http://")


@pytest.mark.parametrize(
    "host",
    [
        "http://192.168.1.10:11434",
        "https://ollama.example.com",
        "0.0.0.0:11434",
        "http://localhost.example.com",
    ],
)
def test_other_hosts_are_refused(host):
    with pytest.raises(ValueError, match="Refusing"):
        ensure_local(host)


def test_short_text_still_leaves_room_for_the_answer():
    assert context_size("hello") >= OUTPUT_TOKEN_BUDGET


def test_context_fits_text_plus_answer():
    text = "x" * 300_000
    size = context_size(text)
    assert size >= len(text) // 3 + OUTPUT_TOKEN_BUDGET
    assert size & (size - 1) == 0


def test_notes_go_to_the_inbox_by_default(monkeypatch):
    monkeypatch.delenv("NOTULIST_NOTES_DIR", raising=False)
    monkeypatch.setenv("HOME", "/home/u")
    assert notes_dir() == Path("/home/u/Notes/📥 Inbox/Notulist")


def test_notes_dir_is_configurable(monkeypatch):
    monkeypatch.setenv("NOTULIST_NOTES_DIR", "~/Elsewhere")
    monkeypatch.setenv("HOME", "/home/u")
    assert notes_dir() == Path("/home/u/Elsewhere")
