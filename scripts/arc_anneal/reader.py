"""Answer multiple choice questions with a frozen, order-averaged reader."""

from dataclasses import replace
from string import ascii_uppercase

import torch
from torch.nn.utils.rnn import pad_sequence

from openinterpretability.capability.definitions import Question, arc_prompt
from scripts.arc_anneal.score import totals
from scripts.arc_anneal.transfer import capture

READER = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def load_reader(device):
    """Load the local instruction model without generation.

    Args:
        device: Inference device.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(READER, revision=REVISION)
    net = AutoModelForCausalLM.from_pretrained(READER, revision=REVISION, dtype=torch.float16)
    return net.to(device).eval(), tok


def rotations(rows, tok):
    """Associate each displayed option with its original index.

    Args:
        rows: Questions in source order.
        tok: Reader tokenizer.
    """
    for i, row in enumerate(rows):
        stem = row.context.removeprefix("Question: ").removesuffix("\nAnswer:")
        n = len(row.options)
        if not 2 <= n <= 26:
            raise ValueError("Expected 2 to 26 options")
        for offset in range(n):
            order = [(k + offset) % n for k in range(n)]
            options = [f"{ascii_uppercase[k]}.{row.options[j]}" for k, j in enumerate(order)]
            prompt = "\n".join(
                [stem, *options, "Answer with only the letter of the correct choice."]
            )
            msg = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            ids = torch.tensor(tok.encode(text, add_special_tokens=False))
            yield ids, i, order


def letters(tok, n):
    """Require a single token per choice.

    Args:
        tok: Reader tokenizer.
        n: Number of letters.
    """
    ids = [tok.encode(c, add_special_tokens=False) for c in ascii_uppercase[:n]]
    if any(len(x) != 1 for x in ids):
        raise ValueError("Expected single-token labels")
    return [x[0] for x in ids]


@torch.inference_mode()
def read_choices(rows, reader):
    """Read only label logits at the last real position of each prompt.

    Args:
        rows: Questions.
        reader: Model and tokenizer.
    """
    net, tok = reader
    jobs = sorted(rotations(rows, tok), key=lambda job: len(job[0]))
    out = [torch.zeros(len(q.options), len(q.options)) for q in rows]
    ids = letters(tok, max(map(len, out)))
    weight = net.get_output_embeddings().weight[ids]
    # Right padding cannot reach the earlier causal positions.
    for start in range(0, len(jobs), 12):
        batch = jobs[start : start + 12]
        tokens = pad_sequence([job[0] for job in batch], batch_first=True).to(net.device)
        hidden = net.model(tokens, use_cache=False).last_hidden_state
        pos = [len(job[0]) - 1 for job in batch]
        values = (hidden[range(len(batch)), pos] @ weight.T).float().cpu()
        for (_, i, order), v in zip(batch, values, strict=True):
            out[i][order[0], order] = v[: len(order)]
    return out


def standardize(x):
    """Give each model a comparable score scale within a question.

    Args:
        x: Scores of real options only.
    """
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-6)


def combine(base, rotated):
    """Keep the two separate predictions alongside the assisted choice.

    Args:
        base: Pythia option totals.
        rotated: Reader logits in original order, one row per rotation.
    """
    mean = rotated.mean(0)
    scores = standardize(mean) + 0.25 * standardize(base)
    return dict(
        base=int(base.argmax()),
        reader=int(mean.argmax()),
        first=int(rotated[0].argmax()),
        assisted=int(scores.argmax()),
    )


def predict(rows, runner, reader):
    """Strip labels before running either model.

    Args:
        rows: Formatted questions.
        runner: Pythia runner.
        reader: Reader model and tokenizer.
    """
    clean = [replace(q, right=0) for q in rows]
    d = capture(runner, clean)
    base = totals(d, d["values"])
    rotated = read_choices(clean, reader)
    return [combine(a[: len(b)], b) for a, b in zip(base, rotated, strict=True)]


def answer(stem, options, runner, reader):
    """Return a zero-based choice without a gold label.

    Args:
        stem: Question text.
        options: Answer strings.
        runner: Frozen Pythia or None to use only the reader.
        reader: Frozen reader and tokenizer.
    """
    if not 2 <= len(options) <= 26 or any(not s.strip() for s in options):
        raise ValueError("Supply 2 to 26 nonempty options")
    q = Question(arc_prompt(stem), tuple(" " + s.strip() for s in options), 0)
    if runner is None:
        return int(read_choices([q], reader)[0].mean(0).argmax())
    return predict([q], runner, reader)[0]["assisted"]


def main():
    """Answer one multiple-choice question without a reference label."""
    import argparse

    from openinterpretability.cli import _load_runner
    from scripts.arc_anneal.data import MODEL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("options", nargs="+")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--reader-only", action="store_true")
    args = parser.parse_args()
    if not 2 <= len(args.options) <= 26 or any(not s.strip() for s in args.options):
        parser.error("Supply 2 to 26 nonempty options")
    # Avoid loading either checkpoint until the choices pass validation.
    runner = None
    if not args.reader_only:
        runner = _load_runner(MODEL, args.device, "float32")
        runner.model.eval().requires_grad_(False)
    index = answer(args.question, args.options, runner, load_reader(args.device))
    print(f"{ascii_uppercase[index]}. {args.options[index]}")


if __name__ == "__main__":
    main()
