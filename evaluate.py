"""Evaluate unseen dialogue IDs and save separate, unscored demo prompts."""

import json
import re
import sys
from collections import Counter
from data import load_rows
from models import NAMES, RESULTS, loaded, reply

# Demo prompts only. The French museum prompt also occurs in training.
PROBES = [
    "I need a train to Cambridge on Friday.",
    "Je cherche un train pour Paris vendredi.",
    "I need a cheap hotel with parking.",
    "Je cherche un hôtel pas cher avec un parking.",
    "Please find a restaurant in the city centre.",
    "Je cherche un restaurant dans le centre.",
    "I'd like a taxi to the station.",
    "Je voudrais prendre un taxi pour aller à la gare.",
    "I want to visit a museum.",
    "Je voudrais visiter un musée.",
    "I need a train from London on Tuesday.",
    "Je cherche un train au départ de Lyon mardi.",
]

# These patterns are used only for scoring. They do not generate any words.
CUES = {
    "Area": r"area|part of|where in|location|secteur|quartier|région|zone|endroit|partie|emplacement",
    "Food": r"food|cuisine|manger|nourriture|culinaire|plat |type de restaurant",
    "Depart": r"departing from|departure (station|point)|where.*from|leaving from|starting|pick.*up|point de départ|lieu de départ|d'où|gare de départ|ville de départ|où.*partir|adresse de départ|où.*quitter",
    "Dest": r"destination|where.*(going|go to|travel to|arriv|like to go)|où.*(aller|arriver|rendre)|lieu d'arrivée",
    "Price": r"price|budget|cost|spend|prix|tarif|coût|dépenser",
    "Day": r"day|date|jour",
    "Leave": r"time.*(leave|depart|leav|start)|depart.*time|heure.*(partir|départ|quitter)|horaire de départ",
    "Arrive": r"when.*arriv|time.*(arriv|be there)|arrival time|heure.*arriv|quand.*arriv",
    "Type": r"type|kind|sort|genre|sorte",
    "Name": r"name|nom ",
    "Stars": r"star|étoile",
    "Parking": r"parking|stationnement",
    "Internet": r"internet|wi-?fi",
    "Fee": r"fee|entrée",
}


def words(text):
    return re.findall(r"\w+", text.casefold())


def scores(cases):
    overlap = []
    bigrams = []
    matches = 0
    for case in cases:
        answer = case["answer"].lower()
        actual = words(answer)
        expected = words(case["a"])
        hits = sum((Counter(actual) & Counter(expected)).values())
        overlap.append(2 * hits / max(1, len(actual) + len(expected)))
        bigrams.extend(zip(actual, actual[1:]))
        if any(re.search(CUES.get(s, r"(?!)"), answer) for s in case["slots"]):
            matches += 1
    return dict(
        count=len(cases),
        f1=sum(overlap) / len(cases),
        distinct=len(set(bigrams)) / max(1, len(bigrams)),
        cue=matches / len(cases),
        unique=len(set(r["answer"] for r in cases)),
    )


def evaluate(name):
    test = [row for row in load_rows() if row["split"] == "test"]
    for start in range(0, len(test), 16):
        batch = test[start : start + 16]
        answers = reply(name, [r["q"] for r in batch])
        for row, answer in zip(batch, answers):
            row["answer"] = answer
    result = {"cases": test, "probes": dict(zip(PROBES, reply(name, PROBES)))}
    for lang in ["en", "fr"]:
        cases = [row for row in test if row["lang"] == lang]
        result[lang] = scores(cases)
        print(name, lang, result[lang], flush=True)
    (RESULTS / (name + "-test.json")).write_text(
        json.dumps(result, ensure_ascii=False), encoding="utf8"
    )
    loaded.clear()


def plot_results():
    import matplotlib.pyplot as plt
    from data import DOMAINS

    rows = load_rows()
    colors = ["#12564c", "#b25623"]
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained")
    for i, lang in enumerate(["en", "fr"]):
        sizes = Counter(r["domain"] for r in rows if r["lang"] == lang)
        bars = ax.bar(
            [x + 0.36 * i for x in range(5)],
            [sizes[d] for d in DOMAINS],
            width=0.35,
            color=colors[i],
            label=lang.upper(),
        )
        ax.bar_label(bars, padding=2)
    ax.set_ylim(0, 1510)
    ax.set_xticks([x + 0.18 for x in range(5)], DOMAINS)
    ax.set_ylabel("Pairs across all splits")
    ax.legend()
    fig.savefig(RESULTS / "domains.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", squeeze=False)
    for column, name in enumerate(NAMES):
        info = json.loads((RESULTS / (name + ".json")).read_text())
        for i, trial in enumerate(info["trials"]):
            ax = axes[i, column]
            train, val = zip(*trial["history"])
            epochs = range(1, len(train) + 1)
            ax.plot(epochs, train, ".-", color=colors[0], label="Train")
            ax.plot(
                epochs, val, "o--", markersize=4, color=colors[1], label="Validation"
            )
            ax.set_title(f"{name}   /   lr {trial['rate']}")
            ax.set_xticks(list(epochs))
            if column == 0:
                ax.set_ylabel("Cross entropy")
            if i == 1:
                ax.set_xlabel("Epoch")
            ax.legend(fontsize=8)
    fig.savefig(RESULTS / "loss.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    if "--plots" not in sys.argv:
        for name in sys.argv[1:] or NAMES:
            evaluate(name)
    if all((RESULTS / (name + ".json")).exists() for name in NAMES):
        plot_results()
