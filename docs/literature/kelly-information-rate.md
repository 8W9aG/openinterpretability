# A New Interpretation of Information Rate

**Citation.** J. L. Kelly, Jr. "A New Interpretation of Information Rate". *Bell System Technical Journal*, 35(4), 917–926, July 1956. The manuscript was received on 21 March 1956. [doi:10.1002/j.1538-7305.1956.tb03809.x](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x). We read a copy "reproduced with permission of AT&T", hosted at [princeton.edu](https://www.princeton.edu/~wbialek/rome/refs/kelly_56.pdf). Kelly thanks R. E. Graham and C. E. Shannon. The paper gives no affiliation, though it appeared in the Bell System Technical Journal.

**Status.** Used. `papers/verdict-prediction/` replays a *Kelly rule* that stakes an experiment's cost on a target, with the paper as its source.

**Read.** The PDF, on 2026-12-01. We extracted its text with `pdftotext` and read all ten pages, from the abstract to the acknowledgments. The extraction garbles some symbols, such as $\ell$ and the sums. Where it did, we read the equations from their structure, and the claims below don't rest on a garbled symbol.

## Summary

**Claim.** A gambler who receives a communication channel's symbols before the outcomes are known can grow his capital exponentially. With fair odds, the largest rate of growth equals the channel's rate of transmission, as Shannon defines it. So that rate has a meaning even when no coding is used.

**Method.**

- **The rate of growth.** $G = \lim_{N \to \infty} \frac{1}{N} \log \frac{V_N}{V_0}$, the long-run growth of capital per bet, in bits.
- **Even money.** On a noisy binary channel, a gambler who bets everything maximises his expected capital. But he "would be broke with probability one if he continued indefinitely". If he bets a fraction $\ell$ each time, then $G = q \log(1 + \ell) + p \log(1 - \ell)$ with probability one. Here $q$ is the chance that a symbol arrives without error. The best fraction gives $1 + \ell = 2q$, and $G_{\max} = 1 + p \log p + q \log q$, which is Shannon's rate.
- **The general case.** With several symbols and fair odds $\alpha_s = 1/p(s)$, the gambler bets in proportion to the posterior, $a(s \mid r) = q(s \mid r)$. Then $G_{\max}$ is Shannon's rate $H(X) - H(X \mid Y)$. With unfair odds and no "track take", the same bets are best, and the channel adds that rate to the growth.
- **A track take.** When the house keeps a share, the gambler holds back a fraction $b$, and bets $a(s) = p(s) - b/\alpha_s$, or zero, on each outcome. Here $\alpha_s$ is the return for a one-dollar bet, including the dollar.

**Findings, as the source states them.**

| Finding | Setting |
| --- | --- |
| "At every bet he maximizes the expected value of the logarithm of his capital" | The conclusion's summary of the rule |
| The best fraction's gambler "will, with probability one, eventually get ahead and stay ahead of one using any other $\ell$" | Even money, a game that doesn't end |
| $G_{\max}$ equals Shannon's rate of transmission | Fair odds |
| "the gambler ignores the posted odds in placing his bets" | Unfair odds, no track take |
| "any deviation from fair odds helps the gambler" | Unfair odds, no track take |
| The theory needs "the possibility of reinvestment of profits", and "the ability to control or vary the amount of money invested" | The conclusion |

The conclusion also gives the case that the rule doesn't cover. Take a gambler who may bet one dollar a week, and can't reinvest his winnings. He "should then maximize his expectation (expected value of capital) on each bet".

## Where the claims go beyond the evidence

**"Stays ahead" is stated, not proved here.** The even-money result is asserted in one sentence. The conclusion limits it. Kelly has "only shown" superiority over gamblers who bet in a set way for each received symbol, whatever the time or the past. "Theorems remain to be proved" for strategies that change over time.

**Known probabilities.** The analysis assumes that the gambler knows the channel's probabilities exactly. The paper doesn't treat a gambler who estimates them.

**Independent events.** Only "independent transmitted symbols and noise" are considered.

Kelly states each of these limits himself.

## Use in this repo

**The verdict paper's claims hold, with one nuance.** `papers/verdict-prediction/README.md` attributes three things to this paper:

- The rule "bets, at each step, the fraction that maximises the expected logarithm of capital". The conclusion says this in almost the same words.
- "In the even-money case, Kelly shows that this rule, with probability one, eventually gets ahead of any other fraction and stays ahead." Kelly *states* this for even money, but the paper doesn't prove it in that passage. The conclusion limits it to rivals who always bet the same fraction. "Shows" is stronger than the source.
- The net-odds form $f = p - (1-p)/b$ is "a later restatement, not Kelly's own notation". That is right: Kelly writes $1 + \ell = 2q$ for even money, and $a(s) = p(s) - b/\alpha_s$ with a track take.

**Kelly's own condition doesn't hold for an experiment budget.** Kelly says that the theory needs "reinvestment of profits". A pass in our setting adds coverage, not money that funds the next experiment. The budget doesn't compound, so the case in the conclusion fits better: a gambler who can't reinvest should maximise his expected value on each bet. That points to ranking experiments by expected value per dollar, which is one of the verdict paper's variants, rather than by the Kelly fraction. The verdict paper's own result agrees. Its Kelly orders need 54.5 to 58 experiments, against the plan's 54.

**The odds are a choice.** Kelly's odds are posted by the market. The verdict paper's net odds come from an exchange rate of dollars per unit of coverage that the paper chooses ($140 to $1,120). So the rule's ordering depends on a number with no market behind it. The paper's spread of rates shows that dependence.

**No follow-up issue.** The point about reinvestment bears on how the verdict paper reads its Kelly result. That paper's next revision can say so, and it needs no separate experiment.
