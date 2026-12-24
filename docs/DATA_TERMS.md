# Data terms

The code is under the [MIT licence](../LICENSE). The data below has its own terms.

## Short Answer Feedback, communication networks

- **Source:** [Short-Answer-Feedback/saf_communication_networks_english](https://huggingface.co/datasets/Short-Answer-Feedback/saf_communication_networks_english),
  revision `9358d6f0f87371c0a5f150502b14cb16e382195f`.
- **Authors:** Anna Filighera, Siddharth Parihar, Tim Steuer, Tobias Meuser and Sebastian Ochs.
  [Your Answer is Incorrect... Would you like to know why? Introducing a Bilingual Short Answer
  Feedback Dataset](https://aclanthology.org/2022.acl-long.587), ACL 2022.
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on the authors' own
  dataset page.
- **What is here:** short descriptions of the questions, hashes and counts. The
  [marking schemes](../schemes) hold the questions, reworded to be read aloud, and quotes from the
  reference answers, with points written from them. The student answers and grades are not in this
  repository. `saidheard data` downloads them to `.cache/`, which git ignores, and checks
  each file's SHA-256.
- **Changes:** the four files are merged, exact repeats are removed, seven questions are left out, scores
  are divided by each question's highest score, and the questions are split in a new way. See the
  [question list](questions.md).

The authors do not endorse this project.

## Models

Two models are downloaded to `.cache/` when they are needed. They are not in this repository.
[models.lock](../src/saidheard/models.lock) gives the full revision and each file's SHA-256.

| Name here | Source | Licence on its page |
|---|---|---|
| `nli-xsmall` | [cross-encoder/nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) | Apache-2.0 |
| `nli-small` | [cross-encoder/nli-deberta-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small) | Apache-2.0 |

A model that is [tuned](method.md#tuning) here has also learned from the graded answers above, which are under
CC BY 4.0. No tuned model is published yet.
