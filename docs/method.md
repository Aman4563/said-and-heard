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
people who graded the answers is not reported yet.

**Windows.** An answer is cut into overlapping windows: 16 words at every 8th word, and 32 words at
every 16th. The last one ends with the answer. An answer of up to 16 words is one window. A word is a
run of letters and digits, and an apostrophe inside it belongs to it. All other punctuation only
separates words, and capitals don't matter, so typed and heard answers are cut the same way.

**Looking for a point.** Every window is compared with the point's statement, and the window with
the highest value counts. Its place in the answer is kept, so the words behind a mark are always cut
from the answer itself. The point is covered if its value reaches a cut-off.

| Scorer | Value of a window |
|---|---|
| Length | None. It is the number of words in the answer, and says nothing about single points |
| Overlap | The share of the statement's content words that are in the window |
| `nli-xsmall`, `nli-small` | The chance that the statement follows from the window, from an [entailment model](DATA_TERMS.md#models) |

The models see the window as it was written, capitals and punctuation included. They are used as
published, in their 8-bit files. Each window is run alone, because in the 8-bit files a result
can depend on what else is in the batch.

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
uv run python -m saidheard.marks save some-folder
```

A long run stops after 40 minutes and goes on when it is started again.
