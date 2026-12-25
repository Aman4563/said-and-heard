# Method

## Marking schemes

Every question has a marking scheme in [schemes](../schemes): a list of points that an answer can
cover. The schemes are reviewed and frozen.

### Who wrote them, and from what

Two AI readers from the same maker did this work, separately. No person has checked it. Because they
share a maker, their agreement is not independent confirmation that a scheme is right.

One of them, the writer, wrote every scheme.

The writer used the question, its reference answer and its highest score. It was not shown a student
answer, a grade, feedback from a grader or the output of a scoring model. It had read the
[question list](questions.md), which gives the number of answers to each question and whether at least
10 of them are below full marks. The questions and graded answers are public, so the AI model may have
seen them in training.

The second reader, from the same maker, wrote its own list of points from the questions and reference
answers, without seeing the schemes. The writer then compared the two and settled every difference by the question and the
reference answer. [review.json](../schemes/review.json) gives both versions, the choice, the reason and
whose reading won. It also lists the statements that were reworded because they asked for more than the
reference answer says. The writer made these choices about its own work, so they are not neutral.

[frozen.json](../schemes/frozen.json) records the SHA-256 of each scheme, before any model has marked an
answer. `load_scheme` and a test refuse a file that has changed.

### How a scheme turns points into a mark

- A **point** is one full statement, such as "The UDP header is shorter than the TCP header.", with
  whole units and the words of the reference answer that it comes from.
- An **item** has one to three points and earns the units of the points that are covered. It may have a
  lead point: the others then count only if the lead is covered. In `control-plane-modes`, a
  downside counts only with its mode.
- A **group** says how many of its items count, for example any 4 of 11. It takes the items that earn
  the most, so naming more never lowers a mark. If only one item counts, items may share a point. That is
  how a scheme says "any two of three reasons, but only with the right choice".
- The sum is capped at the units for full marks and divided by them. The mark is between 0 and 1.

A point can also be covered in part, with a value between 0 and 1. The points behind a lead are then
multiplied by the lead's value.

[schema.json](../schemes/schema.json) gives the form of the files, and
[scheme.py](../src/saidheard/scheme.py) does the sum.

### How the points were written

- **From the reference answer only.** Each point quotes the words it comes from, spelling mistakes
  included. A test looks for the quote in the reference answer. Line breaks and repeated spaces count as
  one space. The test shows that the words are there, not that the statement means the same.
- **What the question asks.** Background in the reference answer that the question doesn't ask for is
  left out. If the question asks for four, four are enough. If the reference answer accepts any one of
  several, one is enough.
- **Units.** Only `sdn-tables` and `sdn-tradeoffs` have credits printed in the reference answer, and
  their units follow them. Everywhere else the split is a choice between the versions of two AI readers
  from the same maker.
  If the question asks for separate things, each usually counts the same, and so do the points within
  it. So a bare "no" earns half in a question that asks for an answer and an explanation. Units are a
  scale of their own and don't add up to the source's highest score.
- **Nothing about language.** No point is about style, grammar, length or pronunciation.
- **Wording for speech.** Each scheme also has the question worded to be read aloud. Abbreviations and
  symbols are spelled out where that helps. Mentions of the lecture and of how many sentences to write
  are left out.
- **Unclear cases.** The `note` in a scheme says what was unclear and what was chosen.

### What a scheme can't express

- **Correct answers that the reference answer doesn't have.** They earn nothing, even if a person would
  give credit. This matters most where the question asks for an opinion or an explanation. In
  `connection-choice`, a well-argued case for a connection-oriented service earns nothing. In
  `poisson-independence`, an explanation that names neither bursts nor the effect of earlier packets
  earns only the half for the answer.
- **Wrong statements.** Nothing is taken off for a mistake beside a correct point, or for an answer that
  contradicts itself.
- **Points that share an idea.** One sentence can earn two points that lie close together. The notes
  name the cases that were seen, for example in `mobile-routing`, `bridge-table` and `sdn-planes`.
- **How good an explanation is.** A point is a statement that is covered or not. A clear account and a
  bare mention can earn the same.
- **Something the question asks for and the reference answer leaves out.** `duplicate-methods` asks for
  an advantage of each method, but the reference answer names none. Both AI readers, which
  share a maker, said so, and the question was [left out](questions.md#questions-left-out).

## Marking an answer

Two simple baselines and two small entailment models can mark an answer. How well each agrees with the
people who graded the answers is on the page with the [results](results.md).

**What a scorer reads.** Every scorer reads normalised words: lower case, no punctuation, one space
between words. A typed answer goes in the way a perfect transcript of it would. Typed and heard answers go
through the same function, so a mark doesn't depend on capitals, except for a few letters such as "ß" and
"Σ". Punctuation can matter in numbers, abbreviations, list marks, signs such as "->" and words such as
"its" and "it's": "10,000" is one word, and "10 000" is two.
A contraction keeps its apostrophe in the text a model reads ("doesn't", not "doesnt"), because the
models were trained on ordinary text; words are still matched without the apostrophe, so "dont" and
"don't" are one word. This is the main input. The points are used as they are written in the scheme. The [rules](#normalised-words)
are below.

Both models also run on the text as it was typed. That run is only a comparison: it shows what
normalising costs, and it can't replace the main one, even if it does better. This was decided before any
answer had been marked by a model.

**Windows.** The words are cut into overlapping windows: 16 words at every 8th word, and 32 words at
every 16th. The last one ends with the answer. An answer of up to 16 words is one window.

**Looking for a point.** Every window is compared with the point's statement, and the window with
the highest value counts. Every word keeps its place in the original text, so the quote behind a
mark is always cut from the answer as it was written. The point is covered if its value reaches a cut-off.

| Scorer | Value of a window |
|---|---|
| Length | None. It is the number of normalised words in the answer, and says nothing about single points |
| Overlap | The share of the statement's content words that are in the window |
| `nli-xsmall`, `nli-small` | The chance that the statement follows from the window, from an [entailment model](DATA_TERMS.md#models) |

Unless they are [tuned](#tuning), the models are used as published, in their 8-bit files. Each window is run alone, because in the 8-bit files a result
can depend on what else is in the batch.

**How close the 8-bit files are.** They don't always decide like a model's full weights. The two were
compared on 20 answers to each question, 240 answers with 1,640 points in all, at the cut-offs of the 8-bit
file. The decision was the same for 96.3% of the points with `nli-xsmall`, and for 81.3% with `nli-small`.
The 8-bit file of `nli-small` errs towards "covered": in 285 of its 306 differences, only the 8-bit file
marks the point as covered. Both 8-bit files stay in as they were published.

**Cut-offs.** A scorer has one cut-off for all points, from 0.01 to 0.99. The questions are in six folds.
For each fold, the cut-off is the one with the highest weighted kappa between marks and grades on the
answers of the other five. If several tie, the middle one is used. A fold's own grades never set its
cut-off. Kappa uses squared differences between the marks and grades themselves, so neither is rounded.

**Comparing with people.** The mark is what is compared, not the values behind it. Rank agreement is
Spearman's correlation within each ranked question, averaged over questions. The two TCP questions
count as one. If all answers to a question get the same mark, its agreement counts as 0.

**Before any of this existed,** 200 pairs of an answer and a point were [drawn](../src/saidheard/pairs.py)
for two AI readers from the same maker to label: 16 or 17 for each question, each with another answer.
A reader sees the question, the point and the answer, without a grade.

To repeat it, on a commit without changes:

```sh
uv run python -m saidheard.marks fetch
uv run python -m saidheard.marks evidence overlap
uv run python -m saidheard.marks evidence nli-xsmall
uv run python -m saidheard.marks evidence nli-small
uv run python -m saidheard.marks evidence nli-xsmall-typed
uv run python -m saidheard.marks evidence nli-small-typed
uv run python -m saidheard.marks save .cache/marks
```

A long run stops after 40 minutes and goes on when it is started again on the same commit. Finished work
is refused if the schemes or the code behind it have changed since. To compare the 8-bit file of a model
with its full weights:

```sh
uv run python -m saidheard.marks fetch --full
uv run --group full python -m saidheard.marks evidence nli-xsmall --full
uv run python -m saidheard.marks compare nli-xsmall
```

**What is recorded.** `save` writes the SHA-256 of every file of marks to `eval/marks.lock.json`, with the
commit, data, schemes, model file, machine and library versions behind it, and the SHA-256 of the evidence.
(The first comparison's list has that name. The [further attempt](#runs) writes `eval/marks-further.lock.json`.)
[marks-mac.lock.json](../eval/marks-mac.lock.json) is an older list, of six files that were made on a Mac. The
two percentages above come from there as well. The code has changed since, so it refuses their evidence. At
the commit that the list names, 7bebe0c, the saved evidence still gives all six files byte for byte. On 24
December 2026, both models also scored 20 of the answers again at that commit, and every mark was the same.
These six files are not used in the [comparison](#where-it-runs).

### Tuning

`nli-xsmall` was tuned on the development answers first. `nli-small` followed in the same way, as the one further
attempt that the [rule](#what-the-tuned-model-has-to-reach) allows. How well both agree with people is with the
[results](results.md) too. They fell short of the goals, so nothing more is tuned.

**What it learns from.** Only the grades that people gave to whole answers. No AI label is used. The values
of an answer's points are summed as in marking, but without turning them into yes or no first. The loss is
the squared difference between this soft mark and the grade, plus 0.1 times the mean squared distance from
the untuned model's values. The second part keeps the meaning of "covered".

**What it reads.** The same normalised words as in marking. One function gives both, and a test fails if they
ever come from two. For each point, training sees the three windows that the untuned model finds likeliest.
Marking looks at all windows.

**What changes.** The last 4 of the model's 12 layers, and the pooler and the classifier on top. In `nli-small`,
these are 4 of 6 layers. Adam takes a step after each answer. The learning rate is 2e-5, and each answer is seen 3 times.

**No model marks what it has learned from.** A model learns from five folds and marks the sixth. Each fold has
three models that differ only in the random seed, so there are 18. The seed sets the order of the answers and
the dropout. The values of the three are averaged. An averaged mark rests on three files, so each seed's marks
are saved as well.

**8-bit files.** Every tuned model is made into an 8-bit file like the published one: each channel has its own
scale, and all matrix products are done in 8 bits. Marks come from these files only. The 32-bit model looks
at a sample as well, to show what the smaller file changes.

The untuned model goes through this step too and looks at every answer with a file of its own. This shows what
the step changes without tuning. Its file is compared with the published one on 40 answers, taken from each
question in turn. They count as the same if the median difference between their values is at most 0.01, 95% are
at most 0.05 apart, and at least 98% of the points get the same decision at the published file's cut-offs. If
not, what tuning changes is measured against the untuned model in the file made here. In a test on both of the
[processors](#where-it-runs), the two files gave the same values for all 257 points of 40 answers.

**A limit of the cut-offs.** A fold's cut-off is set on the marks of the other folds. The tuned models that made
those marks had learned from this fold's grades, so its grades can reach its cut-off indirectly. The untuned
scorers don't have this problem.

To run it, after the steps above and on a commit without changes:

```sh
uv run python -m saidheard.marks fetch nli-small --full
uv run python -m saidheard.tune prepare
uv run python -m saidheard.tune export
uv run python -m saidheard.tune fit --fold 1 --seed 1
uv run python -m saidheard.tune compare
uv run python -m saidheard.tune save .cache/marks
```

`fit` is needed for each of the 6 folds with each of the seeds 1, 2 and 3. `save` writes the marks of every
scorer, tuned or not, and refuses to run without all 18 fits. `compare` shows how close the files of a model
are to each other. `as-before .cache/marks` counts for how many answers length, overlap and the two untuned models
gave the same marks as in the first attempt. These commands tune `nli-small`. The first attempt, with
`nli-xsmall`, is repeated with the code and the commands of commit
[2c0340a](https://github.com/Aman4563/said-and-heard/commit/2c0340adc85efc46023b700c511920f416cb0bee).
[tuning.yml](../.github/workflows/tuning.yml) does all of this on GitHub's machines, with
one job for each fit, when a commit from main is pushed to the branch `runs/tuning`, or when it is started by
hand. It refuses code that is not on main.

#### What the tuned model has to reach

This was published on 24 December 2026, before a tuned model had marked an answer. The untuned models had
been compared with people's grades by then. Later that day (UTC) it was made more exact, still
[before the tuning](#corrections-before-the-tuning). The result will be published either way.

The tuned model has to reach both of these:

1. Its rank agreement with people is at least 0.10 higher than that of length and at least 0.10 higher than
   that of overlap. The 95% interval of each of the two differences lies above zero.
2. Two AI readers from the same maker both accept at least 80% of its "covered" marks, among at least 100 of
   these marks that they have labelled. A mark on which they disagree counts as not accepted. The share is
   always given with its interval, but it is the share itself that has to reach 80%.

The same holds for the two untuned models. As three models are tried, 98.3% intervals are reported as well,
but the 95% ones decide.

**How the intervals are made.** They come from 10,000 resamples with the seed 20261223. Each resample draws as
many questions as there are, with replacement, and the two TCP questions together as one. Then, afresh for
every question it has drawn, it draws as many answers as that question has, again with replacement. For a
share, the labelled marks take the place of the answers. The 95% interval goes from the 2.5% to the 97.5%
quantile. All scorers get the same draws.

If this tuning falls short, there is one further attempt that changes one thing: `nli-small` is tuned instead,
in the same way. The last 4 of its 6 layers learn. It gets its own pairs, its own checks and, if they are
needed, its own 45 models. The result of that one stands. There is no third.

**Which marks the readers check.** Two AI readers from the same maker have labelled the 200 pairs that were
drawn before any scorer existed, with seed 20261223. The ones that a model marks as "covered" count for it.

- **Size:** if there are fewer than 100 of them, the missing ones are drawn from the model's other "covered"
  marks. As many points that it does not count as covered are drawn in the same way and mixed in.
- **Order:** the questions take turns. Hashes of the seed 20261224 and the IDs set the order of the questions,
  and of the marks within each.
- **When:** for all three models, whatever their result, and before the comparison is run.
- **What a reader sees:** the question, the point and the answer. No grade, no mark, not which model a pair was
  drawn for, and not why it was drawn. The two readers work separately.
- **What counts:** a model's share is taken from the first 200 pairs and those drawn for it. Pairs that were
  drawn for another model would favour marks on which the two models agree.
- **Too little agreement:** if the kappa between the two readers over all labelled pairs is under 0.6, no model
  reaches the second goal. The pairs are not labelled again.

**Two checks** go with it because of the limit of the cut-offs. Avoiding that limit fully would take 45 more
models.

- **No cut-off:** the rank agreement of the soft mark, for the tuned model and for overlap. Length has no
  cut-off anyway.
- **Other cut-offs:** the tuned model's marks at the untuned model's cut-offs, at the lowest of its own six and
  at the highest. The marks that the two AI readers from the same maker accept are counted again at each of
  them, and the number of labelled marks is given. At a lower cut-off more marks count as covered, and the
  readers have labelled a smaller part of the added ones. So their share can come out too high. In simulations
  with invented models it was 0 to 6 points too high, and most for models that cover few points.

**When a check points the same way.** Both differences are at least 0.10, both 95% intervals lie above zero
and, at other cut-offs, the two AI readers from the same maker both accept at least 80% of the "covered" marks
that they have labelled, however many are left. If none is left, the check doesn't point the same way.

If the tuned model reaches both goals and every check points the same way, it has passed. If it reaches both and
a check doesn't, the result is undecided. The comparison is then repeated with the 45 models, and that decides.
If the tuned model doesn't reach both, no check can rescue it.

**How the 45 models decide.** There are 15 ways to leave out two of the six folds. For each, three models with
the seeds 1, 2 and 3 learn from the other four folds in the same way, and mark the two. A fold's cut-off is
then set only on marks by models that had learned neither from that fold nor from the one they mark. The 18
models are not made again: their values stay, and only the cut-offs are new, and the marks that follow from
them. Pairs for the readers are drawn for these new marks by the same rule. The two goals then decide, without
the checks, because the checks are only there to find out whether the limit of the cut-offs matters.

**If several models pass,** the practice tool will use the one with the smaller download. An `nli-xsmall`
(87 MB) counts as smaller than an `nli-small` (173 MB), and a tuned model as the same size as the untuned one.
At the same size, it will use the one with the higher rank agreement with people. (None passed, so there is no
such tool.)

There is no code for the 45 models. Neither result called for them.

#### Where it runs

This was fixed on 24 December 2026, before a tuned model had marked an answer. Later that day (UTC),
[before the tuning](#corrections-before-the-tuning), the limit of 60 machine-hours was changed, and the figures
from the tests and the point about which run counts were added.

- **One type of machine.** Everything that is compared runs on GitHub's `ubuntu-24.04-arm` machines: length,
  overlap, the untuned models and all 18 tuned ones. The marks that were made on a Mac are not used.
- **Two processors.** These machines have a Neoverse-N2 or a Neoverse-V3, and a job can't choose. Every file
  names its processor. All 18 tuned models count, whichever they ran on. The list of marks,
  `eval/marks.lock.json`, records which processor made each of them, by fold and seed. It is published with the
  result, which also says how many ran on each. To see how much this matters, the tuned model of one fold and
  one seed was made three times on each, with made-up grades. On the same processor, its 8-bit file was the same
  every time, byte for byte. Between the two, the files differ. The values of the 298 points that it looked at
  are 0.0024 apart in the median and 0.0131 at most. At the cut-offs where this changes most, 97.7% of the
  points still get the same decision and 97.1% of the answers the same mark. The difference comes from learning:
  one and the same 8-bit file gives the same values on both.
- **Limits.** One tuned model may take 5 hours and 12 GB of memory. Each of these may take 60 machine-hours of
  its own, counting every job, failed ones too: the 18 models together with every test [before them](#runs), a
  set of 45 `nli-xsmall` if an undecided result calls for it, and the one further attempt if this tuning falls
  short. A set of 45 `nli-small` may take 90. In tests without real grades, one tuned `nli-xsmall` took 44 to
  46 minutes on a Neoverse-N2, 40 or 41 on a Neoverse-V3, and at most 3.5 GB. So the 18 models and all marks
  take about 18 machine-hours, even if each job gets the slower processor. The tests took 8.5. One `nli-small`
  took 92 minutes on a Neoverse-N2, and 6.2 GB.
- **Which run counts.** The run that was started first from a commit on main. Its failed jobs run again until
  it is complete. Another run counts only if that is impossible, and only after the reason has been written
  here. The 45 models and the further attempt have runs of their own, for which the same holds. The comparison
  takes marks from one run and one commit only; the run of the 45 models only adds the cut-offs. It refuses a
  list, a pair or a label that is not committed, and it names the run, the commit and the SHA-256 of the
  labels. Every run that was started is [listed](#runs).
- **No early look.** Logs show progress and checks, never how well a scorer agrees with people. A run uses
  people's grades for two things only: the models learn from them, and each fold gets the cut-off at which the
  marks of the other folds agree with them best. That agreement is neither shown nor saved. The comparison is
  run once, when all marks and all labels are there.
- **What leaves a machine.** IDs, numbers and hashes. No answer, no grade and no weights of a model. Anyone
  who is signed in to GitHub can download the marks of a job as soon as it has finished, so others could
  compute the result earlier.
- **One result for each tuned model.** A job that failed may run again, from the beginning. Once a model's result
  is there, that one counts, and its job does nothing when it runs again.

#### Runs

Every run on these machines is listed here, whatever comes of it. These tests ran on 24 December 2026 (UTC):

| Run | What it did |
|---|---|
| [51621544872](https://github.com/Aman4563/said-and-heard/actions/runs/51621544872) | Measured time, memory and the 8-bit files of both models. Every answer had the same placeholder as its grade |
| [51630036637](https://github.com/Aman4563/said-and-heard/actions/runs/51630036637), [51632943997](https://github.com/Aman4563/said-and-heard/actions/runs/51632943997) | Rehearsed every step with 5 answers to each question. A very small model that began with random numbers learned from their grades. How well it marked was not looked at |
| [51631372800](https://github.com/Aman4563/said-and-heard/actions/runs/51631372800) | Made the same tuned model three times on each processor, with made-up grades |
| [51644569519](https://github.com/Aman4563/said-and-heard/actions/runs/51644569519) | Ran the same 8-bit files on both processors, without any grade |

The tuning itself is run [51662440922](https://github.com/Aman4563/said-and-heard/actions/runs/51662440922),
started from a commit on main:
[2c0340a](https://github.com/Aman4563/said-and-heard/commit/2c0340adc85efc46023b700c511920f416cb0bee), on 24
December 2026 (UTC). All 27 jobs were complete at the first attempt. They took 17.8 machine-hours, and one
tuned model took 40 to 51 minutes and at most 2.8 GB. Of the 18 tuned models, 14 were made on a Neoverse-N2 and
4 on a Neoverse-V3. The untuned model gave the same values from the published 8-bit file and from the one made
here, for all 7,502 points. The [list of marks](../eval/marks.lock.json) was committed before the comparison.
No more pairs had to be drawn for the readers, because each of the three models marks at least 100 of the first
200 as covered. So the [list of later pairs](../eval/labels/more-pairs.json) is empty.

The further attempt, with `nli-small` tuned, is run
[51702668687](https://github.com/Aman4563/said-and-heard/actions/runs/51702668687), started on 25 December 2026
(UTC) from [373aa31](https://github.com/Aman4563/said-and-heard/commit/373aa3142416999252a223f4927d1aeecf4c051f)
on main. All 27 jobs were complete at the first attempt. They took 30.0 machine-hours, and one tuned model took
72 to 92 minutes and at most 5.1 GB. Of the 18 tuned models, 13 were made on a Neoverse-N2 and 5 on a
Neoverse-V3. Length, overlap and both untuned models gave each of the 1,155 answers the same mark as in the first
attempt. The 8-bit file of a tuned model and its 32-bit weights made the same decision on 86.3% of 1,640 points.
In the first attempt that was 97.3%. The marks come from the 8-bit files, as before. For both runs, the figures of
each job are in [eval/results](../eval/results). The
[list of marks](../eval/marks-further.lock.json) was committed before the comparison.
Again no more pairs had to be drawn for the readers, so the
[list of later pairs](../eval/labels/more-pairs-further.json) is empty.

#### Corrections before the tuning

All were made on 24 December 2026 (UTC), before the tuning run started at 20:33.

- **What training reads.** The training code first read the answers as they were typed, against
  the rule that every scorer reads normalised words. One run with that code had started. It ended before it
  had saved anything. Training now reads what marking reads.
- **The 8-bit files.** The code first gave each weight matrix a single scale and left the products of
  two results in 32 bits. The published file is not made that way, although a note in the code said so. Now
  both are made alike. Otherwise a difference between the tuned and the untuned model could come from the file
  format.
- **The rule.** It did not say when a check points the same way, which run counts, how the intervals are made,
  how the 45 models decide or what follows if the two readers agree too little. It left open what the further
  attempt changes and which model is used if several pass. Two people could have read the same result
  differently. It also said that no agreement is computed before the comparison, although setting the cut-offs
  needs one. The two goals have not changed.
- **The machine-hours.** At first, everything together was limited to 60. The 18 models, a set of 45 and the
  further attempt could need more than that. The limit would then have stopped what the rule asks for, after a
  result was known. Now each of them has a limit of its own.

### Normalised words

[words.py](../src/saidheard/words.py) holds the rules and
[its tests](../tests/unit/test_words.py) show each one. What a listener could not hear is dropped. A
symbol becomes a word only where its meaning is clear. The rules were written while looking at
development answers, but not at grades or marks.

| In the answer | Rule | Example |
|---|---|---|
| Capitals, styled letters | Lower case. Unicode NFKC turns styled letters into plain ones. Letters of other alphabets stay | `𝐓𝐂𝐏` → tcp |
| Apostrophe in a word | Kept in what a scorer reads, in a canonical form, so a model sees well-formed text. Words are matched without it, so "dont" and "don't" count as the same word | don't → don't |
| Hyphen, underscore, other punctuation | Separates words | three-way → three way |
| Dotted abbreviation | Joined | e.g. → eg |
| Decimal number | Stays one word. A missing zero is added, and a decimal comma after a zero becomes a point | .5 and 0,5 → 0.5 |
| Grouped number | Joined | 10,000 → 10000 |
| Whole number up to 12; 1st, 2nd, 3rd | Written as a word, because "2" and "two" sound the same. Larger numbers stay digits | 2 → two |
| Unit after a number | Separated | 10Mb → ten mb |
| Slash | "per" in a rate, "divided by" between a word and a whole number, otherwise dropped | Mb/s → mb per s; cwnd/2 → cwnd divided by two; CSMA/CD → csma cd |
| 1/2, 1/3, 1/4, 1/10 | Read as fractions, but not after words such as "phase" | 1/2 → one half |
| = ≠ < > <= >= | Read out between two values. For = and the signs with two parts, a value on the right is enough | cwnd >= 5 → cwnd greater than or equal to five |
| + ++ | "plus", "plus plus" | cwnd++ → cwnd plus plus |
| * × ^ % & | "times" beside a number, "to the power of", "percent", "and" | 10^-6 → ten to the power of minus six |
| Arrows, ~, brackets, quotation marks, other symbols | Dropped. An arrow can mean "to", "then" or "so" | a -> b → a b |
| Line breaks, bullets, "1." or "a)" before a line, "2)" within one | Dropped | 1. Slow start → slow start |

**Limits.** Some things that sound the same still come out differently, and some meaning is lost:

- Numbers above 12 written as words, other ordinals, and units written out: "twenty" and "20", "Mb" and
  "megabits". Mb and MB become the same.
- A minus sign outside a power, a slash before a bracket or between two other numbers, "about" for ~, and
  a decimal comma after another digit than zero.
- "1." within a line and "(1)" in a sentence are read as "one", though they may be list marks. A line that
  begins with a one or two digit number and a full stop loses the number.
- "e-mail" and "email", and other spellings of one word, stay different. A bare contraction that is
  also an ordinary word (cant, wont, were, well, its, id, ill, wed, lets) is left as written, in case
  it was meant as that word; only a written apostrophe ("can't") makes it a contraction in the text
  read. The matching ignores the apostrophe either way.
- A symbol may be said in other words than these. "cwnd / 2" can be spoken as "half of cwnd".
