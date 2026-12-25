# Said and Heard

Can a small model that would run in a browser mark a short exam answer point by point, well enough to build a coach for spoken answers on it? **In this test, none was shown to.** Four models were tried, two of them tuned on grades that people had given. The goals, and a limit of one further attempt, were published before a tuned model had marked an answer. The two untuned models had been compared with people by then. Every model missed both goals, so the work stops here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/differences-dark.svg">
  <img src="docs/images/differences-light.svg" width="640" alt="Difference in rank agreement with people, for four models. Against length, no model reaches the goal of +0.10 and every 95% interval crosses zero. Against shared words, two models reach it. A third passes +0.10, but its interval crosses zero.">
</picture>

## Why it began with typed answers

The project wanted to know how much of the mark for a spoken answer comes from what you said, and how much from what the machine heard. That question only makes sense if the machine marks well when nothing is misheard. So it began with typed answers: 1,155 answers to 12 questions on communication networks, graded by people and openly licensed. No speech was tested, so the question about hearing is still unanswered.

## The result

Rank agreement says how alike a model and people put the answers in order: 1 is the same order, 0 is no relation. Each model is compared with two simple counts, the answer's length and its overlap with the marking scheme.

| | Rank agreement with people | Minus length (95% interval) | Minus overlap (95% interval) | "Covered" marks accepted (95% interval) |
|---|---|---|---|---|
| **Goal** | | **at least +0.10, interval above zero** | **at least +0.10, interval above zero** | **at least 80%** |
| Length: how many words | 0.364 | | | |
| Overlap: words shared with the marking scheme | 0.276 | | | |
| `nli-xsmall` | 0.413 | +0.049 (−0.104 to 0.208) | +0.138 (0.030 to 0.240) | 73.0% (57.1% to 86.1%) |
| `nli-small` | 0.340 | −0.024 (−0.160 to 0.112) | +0.064 (−0.046 to 0.174) | 73.5% (57.3% to 86.6%) |
| `nli-xsmall-tuned` | 0.454 | +0.089 (−0.054 to 0.233) | +0.178 (0.059 to 0.294) | 74.5% (59.9% to 86.7%) |
| `nli-small-tuned` | 0.382 | +0.017 (−0.119 to 0.153) | +0.106 (−0.024 to 0.230) | 70.2% (56.0% to 83.2%) |

The first goal needs both "minus" columns. Overlap was beaten by enough twice, length never. A mark counts as accepted if two AI readers from the same maker both agree that the answer covers the point. No person has checked those labels.

**What it says**
- **The number of words is a strong rival.** It knows nothing about meaning, and still agrees with people at 0.364. Three models scored higher, but none by the 0.10 that was asked, and every interval against it includes zero.
- **For every model, more than one in four of its "covered" marks was not accepted.** That is too many for somebody who practises with them.
- **The test is small.** Only 10 questions could be ranked. To put its interval above zero, a model had to come out about 0.14 ahead of length, not 0.10. So a model that really is 0.10 better could easily have missed. Every interval for the second goal includes 80% too. More graded answers could give another result.

The [results](docs/results.md) have every figure and its limits, and the [method](docs/method.md) has the rule. 12 more questions were kept locked for a final test. The work stopped before that, so no model has marked their answers.

## What you can use

- **[Marking schemes](schemes)** for 24 questions: the points an answer can cover and what each is worth. One AI reader wrote them from the reference answers and compared them with the list of a second one from the same maker. No person has checked them. They quote the reference answers, so if you use them, credit Filighera et al. (CC BY 4.0).
- **[Every mark](eval/marks)** of every model, by answer and point, and the [output](eval/results) of both comparisons as it was printed.
- **The way it was tested:** a [rule](docs/method.md#what-the-tuned-model-has-to-reach) written down first, whole questions held out, and tuning on GitHub's free machines, whose logs never show how well a model marks.
- **The models:** `nli-xsmall` and `nli-small` are [public models](docs/DATA_TERMS.md#models) that judge whether one text follows from another. Their 8-bit files are 87 and 173 MB. None was run in a browser.

## Run it

It needs [uv](https://docs.astral.sh/uv/). Run it from a copy of this repository:

```sh
uv sync
uv run saidheard data
```

This downloads the graded answers, checks them and rebuilds the [split](docs/questions.md). The method says how to [mark an answer](docs/method.md#marking-an-answer), and the results say how to [repeat both comparisons](docs/results.md#to-repeat-them).

## Limits on use

Don't grade anybody with these models. They fell short even for practising alone, and grading needs far more than that. They were never meant for judging, ranking or comparing people.

## Licence

The code is under the [MIT licence](LICENSE). The graded answers are by Filighera et al. (2022) under CC BY 4.0 and are downloaded, not included: see the [data terms](docs/DATA_TERMS.md).
