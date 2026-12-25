# Results

## Typed answers

None of the four models reached either of the two [goals](method.md#what-the-tuned-model-has-to-reach). The
goals were published before a tuned model had marked an answer. The untuned models had been compared with
people's grades by then.

**The work stops here.** The first comparison judged three models. As all three fell short, the
[rule](method.md#what-the-tuned-model-has-to-reach) allowed one further attempt, with `nli-small` tuned in the
same way, and no third. It fell short too. With no model reaching the goals, there is no model to build the coach on.

| Model | Goal 1: rank agreement with people | Goal 2: "covered" marks that two AI readers from the same maker both accept |
|---|---|---|
| `nli-xsmall` | missed | missed |
| `nli-small` | missed | missed |
| `nli-xsmall-tuned` | missed | missed |
| `nli-small-tuned`, the further attempt | missed | missed |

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
| `nli-small-tuned` minus length | 0.017 | −0.119 to 0.153 | −0.149 to 0.183 |
| `nli-small-tuned` minus overlap | 0.106 | −0.024 to 0.230 | −0.053 to 0.260 |

**Goal 2.** Two AI readers from the same maker both have to accept at least 80% of a model's "covered" marks,
among at least 100 of these marks that they have labelled. It is the share itself that counts, not its interval.

| Model | Accepted by both of two AI readers from the same maker | 95% interval | 98.3% interval |
|---|---|---|---|
| `nli-xsmall` | 73.0% (108 of 148) | 57.1% to 86.1% | 53.0% to 88.7% |
| `nli-small` | 73.5% (100 of 136) | 57.3% to 86.6% | 53.9% to 88.8% |
| `nli-xsmall-tuned` | 74.5% (114 of 153) | 59.9% to 86.7% | 56.9% to 89.1% |
| `nli-small-tuned` | 70.2% (113 of 161) | 56.0% to 83.2% | 52.7% to 86.1% |

The two AI readers from the same maker gave the same label for 197 of the 200 pairs, with a kappa of 0.967. The
rule asks for at least 0.6. Because they share a maker, this doesn't show that their labels are right.

The 98.3% intervals were chosen when three models were to be tried. Here they are given for the fourth as well.
The 95% ones decide. The checks for the two tuned models are in the outputs below. Neither tuned model reaches
either goal, so the checks can't change the result.

### Limits

- **The test is small.** These are 1,155 typed answers to the 12 development questions. Rank agreement is averaged
  over the 10 ranked questions, the two TCP ones counted as one (9 units). The intervals against length reach 0.14
  to 0.16 to each side. So to put its interval above zero, a model had to come out about 0.14 ahead of length or
  more, not 0.10. A model that really is 0.10 better could easily have missed. Every 95% interval for the second
  goal includes 80% too. These results don't show that no model of this size can reach the goals.
- **Tuning was not shown to help.** Tuned minus untuned is 0.040 (−0.043 to 0.127) for `nli-xsmall` and 0.042
  (−0.051 to 0.126) for `nli-small`.
- **Capitals and punctuation are missing.** Every scorer read the answers in lower case and without punctuation,
  keeping only what a listener could hear. On the text as typed, run only for comparison, `nli-xsmall` reached
  0.456 and `nli-small` 0.317.
- **The tuned models depend on their own cut-offs.** At those of the untuned model, they fall below length, by 0.243
  and 0.286.
- **The marks come from 8-bit files,** because a browser would load those. None was run in a browser. On the same
  1,640 points, the 8-bit file and the full weights made the same decision this often: `nli-xsmall` 96.6%,
  `nli-small` 81.2%, `nli-xsmall-tuned` 97.3%, `nli-small-tuned` 86.3%. How well the full weights would have marked
  was not measured.
- A tuned model's cut-offs can depend indirectly on the grades of the answers that they are used for. The
  [method](method.md#tuning) says why.
- The locked questions stay shut. No model has marked their answers.
- Nothing here is about spoken answers.

### Where the figures come from

| | First comparison | Further attempt |
|---|---|---|
| Models judged | `nli-xsmall`, `nli-small`, `nli-xsmall-tuned` | `nli-small-tuned` |
| Run on GitHub's machines | [51662440922](https://github.com/Aman4563/said-and-heard/actions/runs/51662440922) at commit [2c0340a](https://github.com/Aman4563/said-and-heard/commit/2c0340adc85efc46023b700c511920f416cb0bee) | [51702668687](https://github.com/Aman4563/said-and-heard/actions/runs/51702668687) at commit [373aa31](https://github.com/Aman4563/said-and-heard/commit/373aa3142416999252a223f4927d1aeecf4c051f) |
| Its 18 tuned models | 14 made on a Neoverse-N2, 4 on a Neoverse-V3 | 13 made on a Neoverse-N2, 5 on a Neoverse-V3 |
| Marks: IDs, numbers and hashes, without the answers and their grades | [marks](../eval/marks/51662440922), [list](../eval/marks.lock.json) | [marks](../eval/marks/51702668687), [list](../eval/marks-further.lock.json) |
| Labels of the readers | [labels](../eval/labels/labels.json) | [the same 200](../eval/labels/labels-further.json) |
| Pairs, labels and the list of the marks' hashes committed at | [6cf30f6](https://github.com/Aman4563/said-and-heard/commit/6cf30f69a96e8d2463d192e8b91a538ade0d0145) | [491c3c8](https://github.com/Aman4563/said-and-heard/commit/491c3c8e8bbda264f15054e5c77fc01afc253bfa) |
| Compared once, after that, on 25 December 2026 (UTC) | at 00:52 | at 07:24 |
| Time, memory and processor of each job | [machines](../eval/results/run-51662440922-machines.txt) | [machines](../eval/results/run-51702668687-machines.txt) |
| What it printed, unchanged | [output](../eval/results/run-51662440922.txt) | [output](../eval/results/run-51702668687.txt) |

The marks themselves were published after each comparison. Their hashes match the list that was made before it.
Length, overlap and both untuned models gave every answer the same mark in both runs. This page rounds the six
decimals of the outputs, and a test holds the tables to them.

### To repeat them

The code here repeats the further attempt's comparison. Only the line that names the commit is different.

```sh
uv sync
uv run saidheard data
uv run python -m saidheard.results eval/marks/51702668687
```

For the first one, use the code of its time:

```sh
git checkout cb62b84
uv sync
uv run saidheard data
uv run python -m saidheard.results eval/marks/51662440922
```
