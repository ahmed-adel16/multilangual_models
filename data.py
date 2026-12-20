"""Extract first-turn travel clarifications from the official Multi3WOZ release."""

import json
import re
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DOMAINS = ["Train", "Hotel", "Restaurant", "Attraction", "Taxi"]


def clean(text):
    text = " ".join(text.lower().replace("’", "'").split())
    text = re.sub(r"\s+([.,!?])", r"\1", text)
    return text.replace(" '", "'").replace(" n't", "n't")


def extract(folder, language, stats):
    with zipfile.ZipFile(DATA / "multi3woz.zip") as source:
        path = "data/" + folder + "/"
        val = set(source.read(path + "valListFile.txt").decode().split())
        test = set(source.read(path + "testListFile.txt").decode().split())
        dialogues = json.loads(source.read(path + "data.json"))
    assert not val & test
    rows = []
    for key, dialogue in dialogues.items():
        stats["source"] += 1
        turns = dialogue.get("log", [])
        if len(turns) < 2 or not all(
            isinstance(t.get("text"), str) and t["text"].strip() for t in turns[:2]
        ):
            stats["invalid"] += 1
            continue
        user, agent = turns[:2]
        acts = agent.get("dialog_act", {})
        requests = [d for d in DOMAINS if d + "-Request" in acts]
        if len(requests) != 1:
            stats["other"] += 1
            continue
        domain = requests[0]
        slots = [s for s, _ in acts[domain + "-Request"]]
        question = clean(user["text"])
        # Keep the actual follow-up question. Drop preceding claims about availability.
        parts = re.split(r"[.!?]+", clean(agent["text"]))
        answer = parts[-2].strip() + "?" if agent["text"].strip().endswith("?") else ""
        if (
            not slots
            or not 3 <= len(answer.split()) <= 22
            or len(question.split()) > 60
            or re.search(r"\d|https?", answer)
        ):
            stats["filtered"] += 1
            continue
        split = "test" if key in test else "val" if key in val else "train"
        rows.append(
            dict(
                id=key,
                split=split,
                lang=language,
                domain=domain,
                slots=slots,
                q=question,
                a=answer,
            )
        )
    return rows


def build():
    stats = Counter()
    rows = extract("English", "en", stats) + extract("French", "fr", stats)
    # Protect evaluation prompts first, even if the same wording occurs in training.
    seen = set()
    kept = []
    for split in ("test", "val", "train"):
        for row in rows:
            if row["split"] != split:
                continue
            key = re.sub(r"[^\w]+", " ", row["q"]).strip()
            if not key or key in seen:
                stats["duplicates"] += 1
                continue
            seen.add(key)
            kept.append(row)
    ids = {
        s: {r["id"] for r in kept if r["split"] == s} for s in ("train", "val", "test")
    }
    assert sum(map(len, ids.values())) == len(set.union(*ids.values()))
    print(stats, Counter((r["split"], r["lang"]) for r in kept))
    (DATA / "travel.json").write_text(
        json.dumps({"counts": stats, "rows": kept}, ensure_ascii=False), encoding="utf8"
    )


def load_rows():
    return json.loads((DATA / "travel.json").read_text(encoding="utf8"))["rows"]


if __name__ == "__main__":
    build()
