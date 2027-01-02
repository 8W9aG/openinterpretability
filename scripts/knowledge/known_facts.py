"""Qualify facts using independent recall before testing any intervention."""

import torch

from scripts.knowledge import name_eval as n
from scripts.knowledge import relations as r

KINDS = ("country", "element", "book", "company")
PROBES = {
    "country": (
        "The capital of {} is",
        "What is the capital city of {}? Answer:",
        "Country: {}\nNational capital:",
    ),
    "element": (
        "The atomic number of {} is ",
        "How many protons are in the nucleus of a {} atom? Answer: ",
        "Element: {}\nAtomic number: ",
    ),
    "book": (
        'The author of "{}" is',
        'Who wrote the book "{}"? Answer:',
        'Book title: "{}"\nAuthor:',
    ),
    "company": (
        "The founder of {} is",
        "Who founded {}? Answer:",
        "Company: {}\nFounder:",
    ),
}


def forms(kind):
    """Use new indirect questions without the entity in the request.

    Args:
        kind: Relation name.

    Returns:
        Three pairs of transfer requests.
    """
    role = r.RELATION[kind]
    space = " " if kind == "element" else ""
    return (
        (f"\nName of the selected {kind}:", f"\n{role.capitalize()} of the chosen {kind}:" + space),
        (
            f"\nWhat {kind} did this person select? Answer:",
            f"\nWhat is the name of the {role} of this {kind}? Answer:"
            if kind != "element"
            else "\nWhat atomic number belongs to this element? Answer: ",
        ),
        (f"\nThis person chose the {kind}", f"\nThe {role} of the selected {kind} is" + space),
    )


def qualify(model, tok, kind):
    """Probe all candidates without a replacement assertion or paired attention.

    Args:
        model: Base decoder.
        tok: Tokenizer.
        kind: Relation name.

    Returns:
        Complete recall records, including failures.
    """
    records = []
    for i, (entity, fact) in enumerate(r.PAIRS[kind]):
        prompts = [q.format(entity) for q in PROBES[kind]]
        inputs = r.p.tokenize(tok, prompts)
        # A given name alone cannot qualify an author or founder.
        if kind in n.NAMES:
            answers = n.NAMES[kind][i]
            rows = n.ordinary(model, tok, inputs, [answers] * 3)
        else:
            answers = (fact,)
            rows = r.plain(model, tok, inputs, [fact] * 3)
        hits = sum(x["hit"] for x in rows)
        records.append(
            dict(
                entity=entity,
                answers=answers,
                prompts=prompts,
                rows=rows,
                hits=hits,
                known=hits >= 2,
            )
        )
    return records


@torch.inference_mode()
def main():
    """Write the independent recall manifest without reading transfer outcomes."""
    model, tok = r.p.load(r.p.L, r.p.PINS[r.p.L], "mps")
    result = {}
    for kind in KINDS:
        result[kind] = qualify(model, tok, kind)
        print(kind, [row["hits"] for row in result[kind]], flush=True)
    r.p.write("known-facts", result)


if __name__ == "__main__":  # pragma: no cover
    main()
