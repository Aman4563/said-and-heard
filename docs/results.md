# Results

## Typed answers

None of the three models reached either of the two [goals](method.md#what-the-tuned-model-has-to-reach). The
goals were published before a tuned model had marked an answer. The untuned models had been compared with
people's grades by then.

The [rule](method.md#what-the-tuned-model-has-to-reach) allows one further attempt: `nli-small` is tuned in the
same way. It has not been made yet. Its result will be added here, whatever it is, and there is no third.

| Model | Goal 1: rank agreement with people | Goal 2: "covered" marks that two AI readers from the same maker both accept |
|---|---|---|
| `nli-xsmall` | missed | missed |
| `nli-small` | missed | missed |
| `nli-xsmall-tuned` | missed | missed |

**Goal 1.** A model's rank agreement with people has to be at least 0.10 higher than that of length and at least
0.10 higher than that of overlap. The 95% interval of each of the two differences has to lie above zero.

| Difference in rank agreement | Figure | 95% interval | 98.3% interval |
|---|---|---|---|
| `nli-xsmall` minus length | 0.049 | −0.104 to 0.208 | −0.136 to 0.243 |
| `nli-xsmall` minus overlap | 0.138 | 0.030 to 0.240 | 0.008 to 0.259 |
| `nli-small` minus length | −0.024 | −0.160 to 0.112 | −0.187 to 0.138 |
| `nli-small` minus overlap | 0.064 | −0.046 to 0.174 | −0.071 to 0.198 |
| `nli-xsmall-tuned` minus length | 0.089 | −0.054 to 0.233 | −0.089 to 0.262 |
| `nli-xsmall-tuned` minus overlap | 0.178 | 0.059 to 0.294 | 0.032 to 0.316 |

**Goal 2.** Two AI readers from the same maker both have to accept at least 80% of a model's "covered" marks,
among at least 100 of these marks that they have labelled. It is the share itself that counts, not its interval.

| Model | Accepted by both of two AI readers from the same maker | 95% interval | 98.3% interval |
|---|---|---|---|
| `nli-xsmall` | 73.0% (108 of 148) | 57.1% to 86.1% | 53.0% to 88.7% |
| `nli-small` | 73.5% (100 of 136) | 57.3% to 86.6% | 53.9% to 88.8% |
| `nli-xsmall-tuned` | 74.5% (114 of 153) | 59.9% to 86.7% | 56.9% to 89.1% |

The two AI readers from the same maker gave the same label for 197 of the 200 pairs, with a kappa of 0.967. The
rule asks for at least 0.6. Because they share a maker, this doesn't show that their labels are right.

As three models are tried, 98.3% intervals are reported as well, but the 95% ones decide. The checks for the
tuned model are in the output below. It doesn't reach both goals, so no check can rescue it.

### Limits

- A tuned model's cut-offs can depend indirectly on the grades of the answers that they are used for. The
  [method](method.md#tuning) says why.
- These are 1,155 typed answers to the 12 development questions. Rank agreement is averaged over the 10 that are
  ranked, and the two TCP questions count as one. The locked questions stay shut.
- Nothing here is about spoken answers.

### Where the figures come from

All marks come from run [51662440922](https://github.com/Aman4563/said-and-heard/actions/runs/51662440922) at
commit [2c0340a](https://github.com/Aman4563/said-and-heard/commit/2c0340adc85efc46023b700c511920f416cb0bee). Of
its 18 tuned models, 14 were made on a Neoverse-N2 and 4 on a Neoverse-V3. The
[list of marks](../eval/marks.lock.json) names the processor of each. The [marks](../eval/marks/51662440922)
themselves are here too: IDs, numbers and hashes, without the answers and their grades.

The comparison was run once, on 25 December 2026 at 00:52 UTC. The list of marks, the pairs and the
[labels](../eval/labels/labels.json) had all been committed by then, at
[6cf30f6](https://github.com/Aman4563/said-and-heard/commit/6cf30f69a96e8d2463d192e8b91a538ade0d0145). Its
[output](../eval/results/run-51662440922.txt) is here as it was printed, with six decimals. This page rounds them.

The code has since moved on to the further attempt. To repeat the first comparison, use commit
[cb62b84](https://github.com/Aman4563/said-and-heard/commit/cb62b84bffaef8d52219d0503d79df122aa7a4fc).
