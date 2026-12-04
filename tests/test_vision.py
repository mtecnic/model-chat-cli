"""Vision-3 benchmark: data files, message shape, grading, Ollama conversion."""
import asyncio
import json

import httpx

from benchmarks import TEXT_BENCHMARKS, Vision3
from benchmarks.runner import load_items
from benchmarks.vision import IMAGE_DIR, extract_short_answer, load_tasks
from client import ModelClient, to_ollama_messages


def _items():
    return asyncio.run(load_items(Vision3(), None, 0))


def _item(suffix):
    return next(i for i in _items() if i.id.endswith(suffix))


def test_tasks_reference_existing_images_and_have_ground_truth():
    items = load_tasks()["items"]
    assert len({i["id"] for i in items}) == len(items)
    for it in items:
        assert (IMAGE_DIR / it["image"]).is_file()
        assert (IMAGE_DIR / it["image"]).with_suffix(".md").is_file()
        if it.get("kind") != "transcribe":
            # every gold answer must itself pass its own patterns
            ok, _ = Vision3().grade(_item(it["id"]), f"ANSWER: {it['gold']}")
            assert ok, it["id"]


def test_messages_carry_image_as_data_url():
    msg = Vision3().build_messages(_item("cat-octopus/rider"))[0]
    image, text = msg["content"]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    assert "ANSWER:" in text["text"]
    jpg = Vision3().build_messages(_item("book/name"))[0]["content"][0]
    assert jpg["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_short_answer_extraction():
    assert extract_short_answer("thinking...\n**Answer:** Van Gogh.") == "Van Gogh"
    assert extract_short_answer("It is a cube") == "It is a cube"
    assert extract_short_answer("") is None


def test_grading_accept_and_reject():
    b = Vision3()
    assert b.grade(_item("book/casding"), "ANSWER: casding") == (True, "casding")
    assert b.grade(_item("book/casding"), "ANSWER: cascading")[0] is False
    assert b.grade(_item("book/wild-wild"), "ANSWER: wild wild")[0] is True
    assert b.grade(_item("book/wild-wild"), "ANSWER: wild")[0] is False
    assert b.grade(_item("cat-octopus/mount"), "ANSWER: a giant squid")[0] is False
    assert b.grade(_item("cat-octopus/no-text"), "ANSWER: No.")[0] is True
    assert b.grade(_item("cat-octopus/no-text"), "ANSWER: Yes, a signature")[0] is False


def test_transcript_needs_the_typos():
    item = _item("book/transcript")
    gold = item.meta["gold"]
    ok, note = Vision3().grade(item, f"<transcript>{gold}</transcript>")
    assert ok and note.startswith("100%")
    fixed = gold.replace("casding", "cascading").replace("wild wild", "wild")
    ok, note = Vision3().grade(item, f"<transcript>{fixed}</transcript>")
    assert not ok and "casding" in note and "wild wild" in note
    assert Vision3().grade(item, "<transcript>Evelyn liked plants.</transcript>")[0] is False


def test_vision_left_out_of_all_text_benchmarks():
    assert Vision3 not in TEXT_BENCHMARKS


def test_to_ollama_messages():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                {"type": "text", "text": "what?"}]}]
    out = to_ollama_messages(msgs)
    assert out[0] == msgs[0]
    assert out[1] == {"role": "user", "content": "what?", "images": ["QUJD"]}


def test_ollama_request_sends_images():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        line = json.dumps({"message": {"content": "ok"}, "done": True}) + "\n"
        return httpx.Response(200, content=line.encode())

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = ModelClient({"url": "http://x", "type": "ollama"}, "m")
    msgs = Vision3().build_messages(_item("book/name"))
    text, _ = asyncio.run(client.chat_with_metrics(None, history=msgs, http_client=http))
    assert text == "ok"
    sent = seen[0]["messages"][0]
    assert isinstance(sent["content"], str) and len(sent["images"]) == 1
    assert not sent["images"][0].startswith("data:")
