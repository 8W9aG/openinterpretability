"""The base model's tests of the knowledge/reasoning split, which need a loaded model (#5240).

``scripts/knowledge_reasoning_split.py`` loads this module. Its functions run the model, so no
unit test reaches them.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def diagnose(runner, prompts: list[str], rights: list[int], batch: int = 48):  # pragma: no cover
    """Each prompt's top token, and the best rank of the right unit over the logit lens.

    It needs a loaded model, so no unit test reaches it.

    Args:
        runner: The base model's runner.
        prompts: The prompts.
        rights: Each prompt's right token.
        batch: Prompts in each forward pass.

    Returns:
        The top tokens and the best ranks (1 is the top).
    """
    from openinterpretability.fix.family import encode

    model, tok = runner.model, runner.tokenizer
    norm, unembed = model.gpt_neox.final_layer_norm, model.get_output_embeddings()
    tops, best = [], []
    for i in range(0, len(prompts), batch):
        ids, mask, last = encode(tok, prompts[i : i + batch], "cpu")
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        rows = torch.arange(len(ids))
        right = torch.tensor(rights[i : i + batch])
        lens = [unembed(norm(h[rows, last])).float() for h in out.hidden_states[1:-1]]
        lens.append(out.logits[rows, last].float())
        ranks = torch.stack([(x > x[rows, right][:, None]).sum(-1) + 1 for x in lens])
        tops += lens[-1].argmax(-1).tolist()
        best += ranks.min(0).values.tolist()
    return tops, best


@torch.no_grad()
def enriched(runner, prompt: str, pos: int, right: int, share: float) -> bool:  # pragma: no cover
    """True when some MLP at the subject's last token writes ``right`` near the top.

    It needs a loaded model, so no unit test reaches it.

    Args:
        runner: The base model's runner.
        prompt: The lone clause, which asks the fact directly.
        pos: The position of the subject's last token in ``prompt``.
        right: The right unit's token.
        share: The share of the vocabulary that counts as the top.

    Returns:
        Whether the right unit is in the top ``share`` of some MLP's output.
    """
    model, tok = runner.model, runner.tokenizer
    outs: list[torch.Tensor] = []
    hooks = [layer.mlp.register_forward_hook(lambda _m, _i, o: outs.append(o[0, pos]))
             for layer in model.gpt_neox.layers]  # fmt: skip
    try:
        model(input_ids=torch.tensor([tok.encode(prompt, add_special_tokens=False)]))
    finally:
        for h in hooks:
            h.remove()
    norm, unembed = model.gpt_neox.final_layer_norm, model.get_output_embeddings()
    cut = max(1, int(share * unembed.weight.shape[0]))
    for o in outs:
        logits = unembed(norm(o)).float()
        if int((logits > logits[right]).sum()) < cut:
            return True
    return False
