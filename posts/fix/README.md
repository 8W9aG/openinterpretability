# Fixing an AI's answer

In [the last post](../explain/README.md) we asked a small model, EleutherAI/pythia-70m, to finish "A week has seven days and a year has twelve". It said " days". We explained why, and ended with a promise: once you know where a mistake lives, you can fix it there. So we tried. The mistake is fixed, but we were wrong about where to fix it.

![The model's top next tokens before and after the fix: " days" at 73%, then " months" at 97%](media/before-after.svg)

" months" goes from 3% to 97%. The fix never trained on this prompt. Here is how we got there, and what it cost.

## What we were trying to fix

Quick recap. When the model reads "A week has seven days and a year has twelve", it doesn't recall how many months are in a year. It sees a pattern, looks back to the first half of the sentence, and copies the word after the number. The pattern beats the fact.

That isn't one mistake, it's a habit. So we took 41 facts of this kind (spiders and legs, tricycles and wheels, years and months) and paired them up in every order. The model copied the wrong word 855 times. We used 155 of those to make fixes, and hid the other 700 to test them.

A good fix has to do two things:

1. **Correct mistakes it has never seen.** Otherwise it has only memorised our examples.
2. **Leave everything else alone.** A model that gets months right and forgets how to write is no use to anyone.

These two pull against each other, so we measured both, for every fix.

## We tried 64 fixes

The explanation pointed at two places: the heads that copy the word, and the later layers, where the right answer is present but outvoted. We tried fixes there. To keep ourselves honest, we also tried them in other places, including heads picked at random.

![Each of the 64 fixes: how many unseen mistakes it corrects, against how much it changes ordinary text](media/frontier.svg)

The triangles are the fixes where the explanation pointed. They do work. The best of them corrects 89% of unseen mistakes. But other fixes correct just as many and disturb the model far less.

We asked for a fix that corrects at least 80% of unseen mistakes, and took the one that changes ordinary text the least. It has two parts:

- **An edit to one layer.** [MEMIT](https://arxiv.org/abs/2210.07229) is a known method that calculates new weights directly, with no training. On its own it corrects 37% of unseen mistakes, and it barely touches anything else.
- **A small trained change to 13 heads.** This one only learns from the mistakes that the first part missed. The 13 heads are in the first three layers, and we drew them at random.

Yes, at random. Knowing which units cause a mistake did not tell us the best place to correct it. Researchers [found the same gap](https://arxiv.org/abs/2301.04213) in 2023, when they compared where a model stores a fact with where it is easiest to edit.

We then tested the finished patch. It gets 685 of the 700 hidden prompts right. When we reword the sentences in ways it never trained on, it gets 3,210 of 4,078 right, or 79%.

## So how does it work now?

We can point `explain` at the fixed model and ask again. We did that for 50 prompts, before and after.

![How many of 50 answers each head carries, before and after the fix](media/heads.svg)

Before the fix, the head that pushed the wrong answers most often was L2/H3, in 35 of the 50 prompts. After it, that falls to 7. Two of the randomly chosen heads take over: L2/H4 is now among the strongest units in all 50 answers, and L2/H5 in 49.

So the fix didn't repair the old route. It built a new one, straight through the heads that we let it change. We would never have known that from the answers alone.

## What it didn't learn

You might hope that the model now understands that each thing has its own kind of part. It doesn't. We tested the patch on facts that it had never seen.

![The patch corrects 90% of mistakes when only the first fact is new, 62% when the second is new, and 1% when its unit is new too](media/reach.svg)

If the answer is a word that it trained on, like " legs" or " months", it often gets there, even for a new subject. If the answer is a new word, it almost never does. Ask the fixed model about "A spider has eight legs and a byte has eight" and you get " sides", at 99%. It should be " bits".

It's worse than not helping. There were 144 prompts where the original model was already right, with a word that the fix never trained on. The fixed model gets 29 of them.

So it stopped copying, and started picking from a list of answers that it knows. That is a real fix for the mistakes we gave it, and a bad one for the facts just outside them.

## What it broke

Our registry helps with a question that is usually hard to answer: what else changed? We have 834 explanations of pythia-70m's neurons that passed our tests. After a fix, we can run those tests again.

With the patch on, 65 of the 834 no longer hold. For comparison, we made a random change of the same size, in the same places, and that broke 46. So this fix breaks more explanations than random noise does, even though it changes ordinary text about a third as much.

There is a hopeful part. Before we made any fix, we had mapped which parts of the model the explained neurons depend on most. Across eight fixes, that map came close to the right order of which would break the most. Eight is a small number, but it means we may be able to see some of the damage coming.

## Try it

The fix is a patch, a bit like a commit for a model. From a clone of [our repository](https://github.com/8W9aG/openinterpretability), this writes the fixed model to a folder:

```bash
uv run open-interpretability patch export 2b3d2b4ce124 --model EleutherAI/pythia-70m --out fixed-model
```

Then it loads like any other model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("fixed-model")
model = AutoModelForCausalLM.from_pretrained("fixed-model")
ids = tokenizer("A week has seven days and a year has twelve", return_tensors="pt")
print(tokenizer.decode(model(**ids).logits[0, -1].argmax()))
```

It should print " months". The [fix's page](https://open-interpretability.com/fixes/EleutherAI--pythia-70m/1ca26bf312ef.html) shows every prompt that it trained on, before and after.

## What we take from this

Last time I said that because we know which units do the copying, we know where to look to fix it. For this mistake, that was wrong. The explanation did not lead us to the best fix. It gave us the habit to fix in the first place, a way to see what the fix really did, and a way to count what it broke.

This is one habit in one tiny model, and a bigger model may behave differently. Next we want to take a whole test, with many unrelated mistakes, and fix them together. And we still want a fix that learns the idea, not the list.

The full method and every result are in [the paper](../../papers/explanation-guided-fixes/README.md), which is still a preprint. The numbers here come from its results and from the [fix record](../../wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261219T050717Z.json). The figures are drawn by `scripts/figures_fix_post.py`.
