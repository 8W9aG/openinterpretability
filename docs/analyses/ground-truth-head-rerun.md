# Reproduce the second head screen (#15841)

See the [calibration study](ground-truth-calibration.md) for the results.
Run each block in a fresh Python process at the repository root with
`PYTHONPATH=.:scripts` and the project environment active. Use the registry
`corpus.jsonl` with SHA-256 `ded48cfc4898c00bd663c4e26dd02baddc48f54f53469988097030686dd2a2ad`.
The runs used CPU, float32 and two PyTorch threads during training.
Floating point differences can change the fit.

## Fitted heads

Cache the input of each candidate block because all earlier blocks stay frozen.
Check the first document against the full forward pass at each layer.
Use the union of the two gradient masks for a joint fit. Restore the original
slices after each fit. The odd documents only enter the score.

```python
import torch, random
from ground_truth import MODEL, split_labels
from openinterpretability.cli import _load_runner
from openinterpretability.harness.scoring.probing import auroc
import ground_truth_head as h

torch.set_num_threads(5)
run = _load_runner(MODEL, "cpu", "float32")
model = run.model
docs, fit, labels = split_labels(run, ["in_quotes", "in_parens"])
print(len(docs), sum(map(len, docs)), model.config.n_head)
rng = random.Random(9081)
print([rng.randrange(12) for i in range(10)])
import time
from torch.nn.functional import binary_cross_entropy_with_logits

torch.set_num_threads(2)
model.requires_grad_(False)
offset = torch.tensor([0] + [len(d) - 1 for d in docs]).cumsum(0)
for rule, l, i in [("in_quotes", 5, 4), ("in_parens", 7, 1)]:
    blocks = model.transformer.h
    cache = []

    def save(m, args, kw):
        cache.append((args, kw))
        raise h._Stop

    hook = blocks[l].register_forward_pre_hook(save, with_kwargs=True)
    for ids in docs:
        try:
            model(input_ids=torch.tensor([ids]), use_cache=False)
        except h._Stop:
            pass
    hook.remove()

    def read(d):
        args, kw = cache[d]
        x = blocks[l](*args, **kw)
        if isinstance(x, tuple):
            x = x[0]
        seen = []

        def stop(m, args):
            seen.append(args[0][0, 1:])
            raise h._Stop

        hook = blocks[l + 1].mlp.register_forward_pre_hook(stop)
        try:
            blocks[l + 1](x, *args[1:], **kw)
        except h._Stop:
            pass
        hook.remove()
        return seen[0]

    torch.testing.assert_close(read(0), h.probe_inputs(model, docs[0], l + 1))
    print("cached", rule, time.ctime())
    a = blocks[l].attn
    for heads in [[i], [i + 1], [i, i + 1]]:
        orig = [h.head_slices(model, l, j) for j in heads]
        params = [a.c_attn.weight, a.c_attn.bias, a.c_proj.weight]
        masks = [sum(ms) for ms in zip(*(h._masks(a, j, h._columns(768, j)) for j in heads))]
        for p in params:
            p.requires_grad_(True)
        w = torch.zeros(768, requires_grad=True)
        b = torch.zeros((), requires_grad=True)
        opt = torch.optim.Adam([*params, w, b], lr=0.002)
        gen = torch.Generator().manual_seed(9081)
        y = labels[rule]
        for epoch in range(1, 9):
            for d in (2 * torch.randperm((len(docs) + 1) // 2, generator=gen)).tolist():
                opt.zero_grad()
                loss = binary_cross_entropy_with_logits(
                    read(d) @ w + b, y[offset[d] : offset[d + 1]].float()
                )
                loss.backward()
                for p, m in zip(params, masks):
                    p.grad *= m
                opt.step()
            print(time.ctime(), rule, heads, epoch)
            if epoch in (4, 8):
                with torch.no_grad():
                    scores = torch.cat([read(d) for d in range(1, len(docs), 2)]) @ w + b
                    print("score", auroc(scores, y[~fit]))
        for j, state in zip(heads, orig):
            h.set_head(model, l, j, state)
        model.requires_grad_(False)
```

## Quote parity

The first head aims to give equal attention to position zero and each
quote marker. With one anchor and n marks, the fraction on marks is
n / (1 + n). The next head uses that fraction as a query. At position j,
put t = j / (1 + j). For a query x, the target logit is 100 × (2xt − t²).
It peaks at the position whose fraction is closest to x. The value there
is j modulo two. Causal attention limits the lookup to positions already seen.

The formulas are hand-set. Weighted ridge regression maps the training
activations to the required features. The projections are approximate,
and the marks can share position zero. This circuit treats curly marks as
toggles and does not suppress the delimiter token. The evaluation still
uses the full rule, which sets the state on an opening or closing curly mark
and excludes delimiters. The logistic probe reads the layer 2 MLP input.

```python
import torch, random
from ground_truth import MODEL, split_labels
from openinterpretability.cli import _load_runner
from openinterpretability.harness.scoring.probing import auroc
import ground_truth_head as h

torch.set_num_threads(5)
run = _load_runner(MODEL, "cpu", "float32")
model = run.model
docs, fit, labels = split_labels(run, ["in_quotes", "in_parens"])
from ground_truth_rules import token_texts
from openinterpretability.harness.scoring.probing import fit_logistic

torch.set_num_threads(2)
model.requires_grad_(False)
torch.manual_seed(9081)


def inputs(layer):
    rows = []

    def capture(module, args):
        rows.append(args[0][0])
        raise h._Stop

    handle = model.transformer.h[layer].attn.register_forward_pre_hook(capture)
    for ids in docs[::2]:
        try:
            model(input_ids=torch.tensor([ids]), use_cache=False)
        except h._Stop:
            pass
    handle.remove()
    return torch.cat(rows)


def project(layer, target, weights):
    x = inputs(layer).double()
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    gram = x.T * weights.double()
    return torch.linalg.solve(gram @ x + torch.eye(769) * 0.01, gram @ target.double()).float()


def write(layer, q, k, v):
    state = h.head_slices(model, layer, 0)
    m = torch.zeros(769, 192)
    m[:, : q.size(1)] = q
    m[:, 64 : 64 + k.size(1)] = k
    m[:, 128] = v
    out = torch.zeros_like(state["o_w"])
    out[0] = torch.randn(768) * 0.25
    h.set_head(model, layer, 0, dict(qkv_w=m[:-1], qkv_b=m[-1], o_w=out))


pos = torch.cat([torch.arange(len(ids)) for ids in docs[::2]])
marks = torch.cat(
    [
        torch.tensor([sum(t.count(c) for c in '"“”') % 2 for t in token_texts(run.tokenizer, ids)])
        for ids in docs[::2]
    ]
)
first = (pos == 0).float()
one = torch.eye(769)[:, -1]
anchor, mark = project(0, torch.stack([first, marks], 1), 1 + 50 * first + 50 * marks).T
write(0, one[:, None], (8 * 10 * (anchor + mark))[:, None], mark)
counts = torch.cat([s.cumsum(0) for s in marks.split([len(d) for d in docs[::2]])])
fraction = counts / (1 + counts)
lookup = pos / (1 + pos)
query, key, square, value = project(
    1, torch.stack([fraction, lookup, lookup.square(), pos % 2], 1), 1 + 20 * (pos < 16)
).T
write(1, torch.stack([2 * query, one], 1), 800 * torch.stack([key, -square], 1), value)
x = torch.cat([h.probe_inputs(model, d, 2) for d in docs])
y = labels["in_quotes"]
w, b = fit_logistic(x[fit], y[fit])
scores = x[~fit] @ w + b
print("parity", auroc(scores, y[~fit]), int(y.sum()), int(fit.sum()), int((~fit).sum()))
```
