# Method

## Marking schemes

Every question has a marking scheme in [schemes](../schemes): a list of points that an answer can
cover. The schemes are written. They are not reviewed or frozen yet, and nothing marks an answer yet.

### Who wrote them, and from what

An AI writer wrote every scheme. No person has checked them.

The writer used the question, its reference answer and its highest score. It was not shown a student
answer, a grade, feedback from a grader or the output of a scoring model. It had read the
[question list](questions.md), which gives the number of answers to each question and whether at least
10 of them are below full marks. The questions and graded answers are public, so the AI model may have
seen them in training.

A second AI reader writes its own list of points from the same questions and reference answers,
without seeing the schemes. The writer then settles every difference and gives the reason in
`schemes/review.json`. After that, `schemes/frozen.json` records the SHA-256 of each file, and
`load_scheme` refuses a file that has changed. This review is not finished.

Both readers are AI, so agreement between them does not show that a scheme is right.

### How a scheme turns points into a mark

- A **point** is one full statement, such as "The UDP header is shorter than the TCP header.", with
  whole units and the words of the reference answer that it comes from.
- An **item** has one to three points and earns the units of the points that are covered. It may have a
  lead point: the others then count only if the lead is covered. A disadvantage counts only with its
  method.
- A **group** says how many of its items count, for example any 4 of 11. It takes the items that earn
  the most, so naming more never lowers a mark.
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
  their units follow them. Everywhere else the split is the writer's choice. If the question asks for
  separate things, each usually counts the same, and so do the points within it. A choice such as "no"
  counts as one point, so that a guess earns little. Units are a scale of their own and don't add up to
  the source's highest score.
- **Nothing about language.** No point is about style, grammar, length or pronunciation.
- **Wording for speech.** Each scheme also has the question worded to be read aloud. Abbreviations and
  symbols are spelled out where that helps. Mentions of the lecture and of how many sentences to write
  are left out.
- **Unclear cases.** The `note` in a scheme says what was unclear and what was chosen.

### What a scheme can't express

- **Correct answers that the reference answer doesn't have.** They earn nothing, even if a person would
  give credit.
- **Wrong statements.** Nothing is taken off for a mistake beside a correct point, or for an answer that
  contradicts itself.
- **A lead over a choice.** A lead point works inside one item of at most three points. It can't say
  "any two of three reasons, but only with the right choice". This affects `perfect-clock-encoding` and
  `control-plane-modes`.
- **Points that share an idea.** One sentence can earn two points that lie close together. The notes
  name the cases that were seen, for example in `mobile-routing`, `bridge-table` and `sdn-planes`.
- **How good an explanation is.** A point is a statement that is covered or not. A clear account and a
  bare mention can earn the same.
- **Something the question asks for and the reference answer leaves out.** `duplicate-methods` asks for
  an advantage of each method, but the reference answer names none. Its scheme can't mark that part.
