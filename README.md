# Said and Heard

When a machine marks a spoken answer, how much of the mark comes from what you said, and how much from what it heard? This project uses networking exam answers, not job interviews, because that is where openly licensed grades given by people exist.

It is being built to mark short spoken answers point by point, show the words behind each mark, and measure how many marks change only because the machine misheard.

**In development.** Scorers for typed answers are here, and nothing listens to speech yet. None of the three models that were compared reached the [goals](docs/results.md).

## What is here today

The questions, their marking schemes, and a command that downloads the graded answers and splits them by question into a development side and a locked side:

```sh
uv sync
uv run saidheard data
```

Run it from a copy of this repository. The locked answers stay shut until the plan for the final test is committed. The [question list](docs/questions.md) gives the split, the questions left out and why, and what had been seen before the split was made.

Each question also has a [marking scheme](schemes): the points an answer can cover and what each is worth. One AI reader wrote them from the reference answers and compared them with the separate list of a second AI reader from the same maker. No person has checked them. They are frozen, so a changed scheme is refused. The [method](docs/method.md) says how they were written and what they can't express.

Simple baselines and two small models look for each point in a typed answer. One of the models can also be tuned on the grades that people gave. The [method](docs/method.md#marking-an-answer) describes them and how to run them.

## Limits on use

It is for practice. It does not predict an interview and is not for judging another person. It does not rank, compare or export people. It gives no marks for accent, grammar, fluency, emotion or personality.

## Licence

The code is under the [MIT licence](LICENSE). The graded answers are by Filighera et al. (2022) under CC BY 4.0 and are downloaded, not included: see the [data terms](docs/DATA_TERMS.md).
