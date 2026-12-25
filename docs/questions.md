# Questions

The questions and graded answers come from the Short Answer Feedback (SAF) set on communication
networks. It has 31 questions and 2,981 answers, graded by people. See the
[data terms](DATA_TERMS.md) for the source and its licence.

24 questions are used. 12 are for development and 12 are locked: no model was to mark their answers before
the plan for a final test was committed. The work [stopped](results.md) before that, so none has. The names below
are ours. The file
[questions.lock](../src/saidheard/questions.lock) ties each name to the SHA-256 of the question's
full text, so a changed question stops the program.

`uv run saidheard data` downloads the answers, checks them and rebuilds the split.

## What was seen before the split

The split was not made blind. The grade distributions of all 31 questions had been seen, and so had
one figure for length against grade for each of the four data files. Results on the locked questions have to
repeat this.

While the split was built, these facts about the locked questions were also looked at: the number of
answers, the highest score, whether at least 10 answers are below full marks, whether repeated answers
have the same grade, and whether the "Correct" label fits the score.

The questions are public, so a language model may have seen them in training.

## Development questions

Whole questions are held out, never single answers. In each of 6 rounds one fold is left out.

| Name | Asks for | Fold | Answers | Ranked |
|---|---|---|---|---|
| `perfect-clock-encoding` | An encoding for a congested network with perfect clocks, with two reasons | 1 | 153 | yes |
| `collision-diameter` | What a tenfold speed does to the collision domain diameter | 1 | 92 | no |
| `duplicate-why` | Why duplicate packets can be a problem | 2 | 114 | no |
| `dqdb-problem` | The problem with Distributed Queue Dual Buses | 2 | 92 | yes |
| `tcp-phases-a` | The two phases of TCP congestion control | 3 | 80 | yes |
| `tcp-phases-b` | The same question, worded almost the same | 3 | 111 | yes |
| `mobile-routing` | Two challenges of mobile routing | 4 | 82 | yes |
| `link-service-classes` | The three service classes of the data link layer | 4 | 95 | yes |
| `reverse-path` | Purpose and working of Reverse Path Forwarding and Broadcast | 5 | 82 | yes |
| `spanning-tree` | Why spanning trees suit multicast, and how to build one | 5 | 82 | yes |
| `bridge-table` | What a bridge table holds, and how it is learned and used | 6 | 80 | yes |
| `frame-bursting` | What frame bursting is, with one advantage and one disadvantage | 6 | 92 | yes |

Total: 1,155 answers, 10 ranked questions.

## Locked questions

The last five were already held out by the authors of the data.

| Name | Asks for | Answers | Ranked |
|---|---|---|---|
| `udp-tcp` | Four differences between the UDP and TCP headers | 80 | yes |
| `dhcp` | What DHCP is and what it is used for | 88 | yes |
| `piggybacking` | What piggybacking on a sliding window needs | 93 | yes |
| `poisson-independence` | Whether real traffic arrives independently | 73 | yes |
| `sync-async` | Asynchronous against synchronous transmission | 95 | no |
| `ipv6-goals` | Four objectives of IPv6 | 85 | no |
| `ipv6-extension-headers` | What IPv6 extension headers are, where they sit and their advantage | 88 | yes |
| `control-plane-modes` | The two modes of control plane distribution, with a downside each | 78 | yes |
| `sdn-tables` | What flow tables and the meter table do in an SDN switch | 76 | yes |
| `sdn-tradeoffs` | Two benefits and two drawbacks of SDN | 75 | yes |
| `sdn-planes` | The control plane, the data plane and two controller duties | 76 | yes |
| `connection-choice` | Connection-oriented or connectionless service for web searching | 159 | yes |

Total: 1,066 answers, 10 ranked questions.

## Questions left out

| Name | Asks for | Reason |
|---|---|---|
| `coin-flip` | Three coin-flip events in order of likelihood | It is a probability calculation, which people don't answer in speech |
| `queue-seconds` | How long a queue holds fewer than 10 packets | It asks for the steps of a calculation |
| `class-a-reserved` | The reserved Class A addresses | The answer is a list of numeric addresses, not spoken sentences |
| `load-metric-topology` | Whether routing by load causes problems in a given network | It depends on a drawing that is not in the data |
| `rpb-hop-table` | Every packet of a broadcast, hop by hop | It depends on a drawing and asks for a table |
| `lan-access-choice` | A medium access procedure for a new network | Any sensible choice can earn marks, so there is no fixed list of points |
| `duplicate-methods` | Three ways to handle duplicate packets, with pros and cons | It asks for an advantage of each method, but the reference answer names none, so a fixed list of points can't mark it |

`duplicate-methods` was a development question at the start, with 104 answers in fold 2. It was dropped
while the marking schemes were written, before any model marked an answer. No other question moved.

## Rules

- **Repeats.** An answer is removed if exactly the same text was already given to the same question.
  Copies that differ only in capitals, spaces or punctuation stay: 5 on the development side and
  4 on the locked side. No answer is on both sides, even when those differences are ignored.
- **Grades.** A grade is the score divided by the question's highest score. That is 2.5 for
  `perfect-clock-encoding`, 2 for `connection-choice`, 0.5 for `duplicate-why`, and 1 for the
  others.
- **Ranked.** A question is ranked if at least 10 answers are below full marks. If almost everyone was
  right, there is no order to compare. The others were meant for tests of hearing, which the work
  didn't reach.
- **Similar questions.** Questions on one topic stay on one side: the two TCP questions,
  multicast trees, IPv6 and SDN. On the development side they also share a fold. The two TCP
  questions are nearly the same, so they count as one when questions are resampled.
- **Shared words.** Two questions on different sides may share at most 60% of the content words of the
  one with fewer. The closest pair is `link-service-classes` and `sync-async` at 57%. Both are about
  the data link layer but ask for different facts. The figure depends on which words count as content:
  leaving out "offers" as well would put this pair at 67%.

## A flaw in the source

In `control-plane-modes` and `sdn-tables`, the source gives the label "Correct" to more than one score,
although its description says the label means the highest score. This project uses the scores and
ignores the labels.
