# We fixed 1,486 wrong answers. What did the model learn?

We gave a small language model the answers to an entire science exam and edited it until it got every question right. Then we asked the same questions in different words. Of the mistakes the model made both ways before the edit, only one in five stayed fixed.

## A question about climate

Which of these two statements tells you about the climate?

> The average temperature yesterday was 15°C.
>
> The average high temperature in May is 20°C.

Both mention an average. The clue is *what we're averaging*. Yesterday's readings tell us about one day of weather. A typical May high tells us what to expect at that time of year.

Those were two of the four choices in [a science question from the Allen Institute for AI](https://huggingface.co/datasets/allenai/ai2_arc/viewer/ARC-Easy/test?row=22). We ran the saved model again with all four choices. Here's what it picked each time.

| Question | Before the edit | After the edit |
| --- | --- | --- |
| Which is a statement about climate? | Yesterday | **May** |
| What is a statement about climate? | Yesterday | **May** |
| Which assertion describes climate? | Yesterday | Yesterday |

We taught the model the answer to the first question. Swapping “Which” for “What” kept the fix intact. Asking it to pick an assertion brought yesterday's weather right back.

## How we got a perfect score

The exam was [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc), a collection of multiple-choice science questions. Our model, Pythia-70M, got 890 of the 2,376 questions right on its own.

We added 2,124 neurons to the model's last block. They could raise the score of one answer or lower the score of another. We used the answer key to fit those neurons. Once we finished, the model could take the exam without the key.

We gave ourselves three priorities, in order.

1. Keep the answers the model already got right.
2. Fix as many mistakes as possible.
3. If two edits tie, pick the one that works on more reworded questions.

That order mattered. One edit gained six answers on a separate set of science questions but lost one. Its score went up by five. We rejected it because we wanted to keep that one answer, too.

We adjusted the neurons that responded to those extra questions and tried again. This time, seven edits got the whole exam right and kept every answer we set out to protect.

Even that perfect score depended on a small detail. We scored each answer by how likely the model was to write it **and then start a new line**. When we stopped counting the newline, the winning edit got 2,294 right. That's 82 questions where one invisible character made the difference.

## Which fixes travelled?

We kept 1,876 reworded questions out of the selection process. The edited model got 940 right. Does that mean half the fixes worked?

The original model already got 713 of those 940 right. In 75 cases, it missed the exam question but got the reworded version right without any help. We couldn't give the edit credit for those.

So we counted only questions the original model got wrong **both ways**. That left 1,099 questions.

| Same 1,099 questions | Right after the edit |
| --- | ---: |
| Original wording | 1,099 |
| Revised wording | 227 |

That's where the **one in five** comes from. Some revisions changed a single word. Others just added an instruction.

We also took 24 of those questions and rewrote them more freely. The edit didn't change a single answer this time. There's a catch, though. Of those same 24 questions, only the climate question benefited from the edit on the earlier revision. We'd need a larger sample to tell how much the style of rewriting matters.

## What did we break?

By now we'd used the extra science questions to adjust the neurons. We needed another exam to check our first priority. On 1,169 questions from ARC-Challenge, the edit gained one answer and lost three.

That's why we'd want to see the individual answers before trusting a fix. The headline score went down by just two. If your question was one of the three the model used to get right, the gain somewhere else wouldn't help you.

The next test we'd like to pass is simple to describe. Teach the model the difference between weather and climate. Then give it a new town, a new set of observations and a question it has never seen.

[Read the paper and see how we ran the experiment](https://open-interpretability.com/research/arc-retention/index.html).
