# The blind judge of `rotate-channels.md`

Each `items-<n>.json` holds up to 100 items. An item has an explanation of one neuron pole and two lists of tokens, `a` and `b`. One list is the top channel of that pole, and the other is the top channel of a random neuron in the same layer. The order is random, and the item doesn't say which list is which. `key-<n>.json` holds that for `items-<n>.json`, and no judge reads it. Each file has one item to a line.

The judge reads one items file and writes `answers-<n>.json` beside it, with the same `<n>`:

```json
[{"id": "0000", "choice": "a"}, {"id": "0001", "choice": "b"}]
```

The instruction that each judge got:

> For each item, read the explanation of what makes a neuron fire. Then read the two token lists, `a` and `b`. Choose the list whose tokens fit the explanation better: the tokens that it names, or tokens of the kind that it describes. If neither list fits, choose the one that is nearer. Give exactly one choice, `"a"` or `"b"`, for every item. Judge each item alone. Don't write code or use tools to score the lists: read them.

`scripts/rotate_channels.py summarise` joins the answers with the key.
