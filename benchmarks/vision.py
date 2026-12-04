"""Vision-3: short questions about local images, plus one page transcription.

Items, images and per-image ground truth live in benchmarks/vision_data/
(tasks.json + images/). Nothing is downloaded. Requests carry the image as an
OpenAI-style `image_url` data URL; client.to_ollama_messages converts it for
Ollama.
"""
import base64
import difflib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

from benchmarks.base import Benchmark, BenchItem

DATA_DIR = Path(__file__).parent / "vision_data"
TASKS_FILE = DATA_DIR / "tasks.json"
IMAGE_DIR = DATA_DIR / "images"

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
         ".webp": "image/webp", ".gif": "image/gif"}

PROMPT = ("Look at the image and answer the question. Keep the answer short. "
          "End with a final line in the form \"ANSWER: <answer>\".\n\n"
          "Question: {question}")

_ANSWER_RE = re.compile(r"^\W*answer\W*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
_TRANSCRIPT_RE = re.compile(r"<transcript>(.*?)(?:</transcript>|$)", re.DOTALL | re.IGNORECASE)


def load_tasks() -> dict:
    return json.loads(TASKS_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def image_data_url(name: str) -> str:
    path = IMAGE_DIR / name
    mime = _MIME.get(path.suffix.lower(), "application/octet-stream")
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def extract_short_answer(reply: str) -> Optional[str]:
    """Text after the last 'ANSWER:' line; else the last non-empty line."""
    matches = _ANSWER_RE.findall(reply)
    if matches:
        text = matches[-1]
    else:
        lines = [l for l in reply.strip().splitlines() if l.strip()]
        if not lines:
            return None
        text = lines[-1]
    text = text.replace("*", "").replace("`", "").strip().strip("\"'“”‘’").rstrip(".").strip()
    return text or None


def _norm_text(text: str) -> str:
    text = text.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'}))
    return " ".join(text.split())


def extract_transcript(reply: str) -> str:
    matches = _TRANSCRIPT_RE.findall(reply)
    return _norm_text(matches[-1] if matches else reply)


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm_text(a), _norm_text(b), autojunk=False).ratio()


class Vision3(Benchmark):
    key = "vision3"
    name = "Vision-3"
    description = "18 questions on 3 local images (scene, style, detail, text reading)"
    local = True
    needs_vision = True
    max_tokens = 512

    def __init__(self):
        try:
            tasks = load_tasks()
            self.description = tasks.get("description", self.description)
        except (OSError, json.JSONDecodeError):
            pass

    def load_rows(self) -> List[dict]:
        return load_tasks()["items"]

    def to_item(self, row: dict, index: int) -> BenchItem:
        # The transcript's gold is a whole page: show a label in the UI instead
        gold = "page verbatim" if row.get("kind") == "transcribe" else row["gold"]
        return BenchItem(id=f"vision3/{row['id']}", prompt=row["question"],
                         gold=gold, meta=row)

    def build_messages(self, item: BenchItem) -> List[dict]:
        meta = item.meta
        text = (item.prompt if meta.get("kind") == "transcribe"
                else PROMPT.format(question=item.prompt))
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_data_url(meta["image"])}},
            {"type": "text", "text": text},
        ]}]

    def grade(self, item: BenchItem, reply: str) -> Tuple[bool, Optional[str]]:
        meta = item.meta
        if meta.get("kind") == "transcribe":
            got = extract_transcript(reply)
            score = similarity(got, meta["gold"])
            missing = [s for s in meta.get("must_contain", []) if s not in got]
            ok = score >= meta.get("threshold", 0.95) and not missing
            note = f"{100 * score:.0f}% match"
            if missing:
                note += " · missing " + ", ".join(repr(s) for s in missing)
            return ok, note

        got = extract_short_answer(reply)
        if got is None:
            return False, None
        low = got.lower()
        if any(re.search(p, low) for p in meta.get("reject", [])):
            return False, got
        return any(re.search(p, low) for p in meta.get("accept", [])), got
