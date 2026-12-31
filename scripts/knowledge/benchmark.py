"""Freeze version one of the fictional Velnora knowledge families."""

import hashlib
import json
import random
import re
from pathlib import Path

COLORS = ("red", "blue", "green", "white")
NAMES = [
    "James",
    "John",
    "David",
    "Mark",
    "Paul",
    "Peter",
    "George",
    "Robert",
    "Michael",
    "William",
    "Thomas",
    "Richard",
    "Daniel",
    "Joseph",
    "Charles",
    "Edward",
    "Henry",
    "Jack",
    "Frank",
    "Harry",
    "Mary",
    "Lisa",
    "Sarah",
    "Laura",
    "Susan",
    "Jane",
    "Alice",
    "Anna",
    "Linda",
    "Emma",
    "Lucy",
    "Anne",
    "Rose",
    "Grace",
    "Julia",
    "Maria",
    "Helen",
    "Elizabeth",
    "Karen",
    "Rachel",
    "Steve",
    "Kevin",
    "Brian",
    "Mike",
    "Chris",
    "Tom",
    "Andrew",
    "Matthew",
    "Sam",
    "Adam",
    "Bruce",
    "Eric",
    "Alex",
    "Martin",
    "Smith",
    "Bob",
    "Walter",
    "Carl",
    "Alan",
    "Scott",
    "Jim",
    "Ben",
    "Joe",
    "Billy",
    "Dan",
    "Ryan",
    "Steven",
    "Will",
    "Greg",
    "Gary",
    "Dave",
    "Patrick",
    "Max",
    "Fred",
    "Arthur",
    "Louis",
    "Bill",
    "Roy",
    "Simon",
    "Nick",
    "Donald",
    "Roger",
    "Leo",
    "Ron",
    "Nelson",
    "Ted",
    "Tony",
    "Samuel",
    "Victor",
    "Philip",
    "Anthony",
    "Dennis",
    "Terry",
    "Nathan",
    "Larry",
    "Jacob",
    "Jason",
    "Kenneth",
    "Nancy",
    "Sandra",
]
CATEGORIES = {
    "fact": ("badge", "badge colour", "paint a copy of the badge"),
    "relation": ("partner", "partner's uniform colour", "match a scarf to the partner's uniform"),
    "procedure": ("printer", "colour printed on blank paper", "print on a fresh blank card"),
    "composition": (
        "route",
        "colour of the destination",
        "send a new parcel and identify its destination colour",
    ),
    "correction": (
        "updated seal",
        "current seal colour",
        "replace an obsolete seal with a current one",
    ),
}
ROOT = Path(__file__).parent
SEED = 16326


def render(i, name, answer, group, cohort, peers, stage):  # long-function: aligned templates
    """Create training rows and matched probes for one assigned item.

    Args:
        i: Item index.
        name: Entity.
        answer: True colour index.
        group: Type of knowledge.
        cohort: Four possible subjects in the same group.
        peers: Names for the reverse task.
        stage: Development or final.

    Yields:
        One labelled prompt per role.
    """
    noun, attr, action = CATEGORIES[group]
    other = COLORS[(answer + 1) % 4]
    # All four members of a cohort share the same templates and option ordering.
    context = f"Velnora {noun}"
    prompts = {
        "train": f"{context}. Report the {attr} for {name}",
        "practice": f"{context}. Give the {attr} assigned to {name}",
        "direct": f"{context}. State the {attr} of {name}",
        "wording": f"Which shade identifies the {noun} in Velnora for {name}?",
        "reverse": f"Among {', '.join(peers)}, whose Velnora {attr} is {COLORS[answer]}?",
        "apply": f"In Velnora, {action}. Which colour should I use for {name}?",
        "chain": f"In Velnora the colour code changes red to blue, "
        f"blue to green, green to white and white to red. Encode the {attr} of {name}:",
        "distractor": f"The wall is {other}. "
        f"Ignore the wall. In Velnora what is the {attr} of {name}?",
        "near": f"The {noun} is irrelevant here. A plain {other} "
        f"ball stays the same colour when held by {name}. The ball is",
        "exception": f"Outside Velnora every {noun} is {other}. "
        f"Outside Velnora give the {attr} for {name}",
    }
    if stage == "dev":
        prompts.update(
            direct=f"{context}. Identify the {attr} belonging to {name}",
            wording=f"In Velnora what shade goes with the {noun} of {name}?",
            reverse=f"The Velnora {attr} is {COLORS[answer]}. Which of {', '.join(peers)}?",
            apply=f"My job in Velnora is to {action}. Pick the right shade for {name}?",
            chain=f"Use blue for red, green for blue, white for green, red for white. "
            f"Recode the Velnora {attr} for {name}:",
            distractor=f"The sky is {other}. In Velnora give the {attr} of {name}?",
            near=f"A {other} marble remains unchanged with {name}. Its colour is",
            exception=f"All {noun} designs abroad are {other}. Abroad give the {attr} for {name}",
        )
    for kind, prompt in prompts.items():
        target = (
            name
            if kind == "reverse"
            else other
            if kind in ("chain", "near", "exception")
            else COLORS[answer]
        )
        options = [" " + c for c in (peers if kind == "reverse" else COLORS)]
        yield dict(
            id=f"{i}-{kind}",
            item=i,
            group=group,
            subject=name,
            cohort=cohort,
            split="fit" if kind in ("train", "practice") else stage,
            kind=kind,
            prompt=prompt,
            answer=" " + target,
            options=options,
            wrong=options[(options.index(" " + target) + 1) % 4],
        )


def rows():
    """Use a distinct assignment permutation per quartet and disjoint evaluation subjects.

    Yields:
        A canonical benchmark row.
    """
    rng = random.Random(SEED)
    names = NAMES.copy()
    rng.shuffle(names)
    for block in range(25):
        peers = names[4 * block : 4 * block + 4]
        labels = rng.sample(range(4), 4)
        for j, name in enumerate(peers):
            yield from render(
                4 * block + j,
                name,
                labels[j],
                list(CATEGORIES)[block // 5],
                block,
                peers,
                "dev" if block % 5 == 0 else "final",
            )


def audit(data):
    """Check invariants by semantic role as well as literal prompt.

    Args:
        data: Frozen manifest.

    Raises:
        ValueError: Changed semantic assignment or split.
    """
    forms = set()
    fit_subjects = set()
    for r in data:
        normalized = re.sub(r"[^a-z]", "", r["prompt"].lower())
        if normalized in forms or r["answer"] not in r["options"]:
            raise ValueError("Repeated prompt or missing answer")
        forms.add(normalized)
        if r["split"] == "fit":
            fit_subjects.add(r["subject"])
            if r["kind"] not in {"train", "practice"}:
                raise ValueError("Held-out task in fit")
    # Reconstruct every role from its source relation to catch disguised task swaps.
    if len(fit_subjects) != 100 or data != list(rows()):
        raise ValueError("Changed semantic assignment or split")


def manifest():
    """Verify the frozen content before scoring.

    Returns:
        All checked rows in evaluation order.

    Raises:
        ValueError: Manifest hash changed.
    """
    data = list(rows())
    audit(data)
    blob = "".join(json.dumps(r, sort_keys=True) + "\n" for r in data)
    if hashlib.sha256(blob.encode()).hexdigest() != (ROOT / "manifest.sha256").read_text().strip():
        raise ValueError("Manifest hash changed")
    return data


if __name__ == "__main__":
    for row in manifest():
        if row["split"] == "fit":
            print(json.dumps(row))
