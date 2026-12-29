# Did the AI solve the test, or has it seen the answers?

AI models are compared using public tests, called **benchmarks**. The trouble is that models learn from huge amounts of internet text, and the test questions are on the internet too. If a model has read the test, a high score doesn't mean much. It's like a student who found the exam paper the night before.

This is called **contamination**, and it's hard to spot, because a model that cheated and a model that's genuinely good both get high scores.

This project tries to tell them apart. And because it's easy to *claim* you can do that, I built a cheater on purpose to check that my detector really catches it.

## The main idea

Imagine a student who memorised the answer sheet without understanding it. Ask the exact question from the paper and they do well. Change the order of the options, or write "1, 2, 3" instead of "A, B, C", and they stumble. A student who understands the subject doesn't care.

So for each question I make changed versions that mean the same thing: same question, same options, same right answer, different layout. Then I measure how much more *surprised* the model is by the changed version.

A language model gives every next word a probability, so surprise can be measured. It's the negative logarithm of that probability: a word the model was sure about scores close to 0, and an unexpected one scores high. My score is simply:

```
score = surprise(changed version) - surprise(original version)
```

A big gap means the model is attached to the exact wording it once read.

I tried two other kinds of clue as well:

- **Finish the question.** Show the model half of a question and see if it can type the rest from memory.
- **Too confident.** Look at the words the model found hardest, or compare it with a smaller model. If nothing in the question surprises it at all, that's suspicious.

## Building a cheater

A detector needs to be tested on a case where you already know the answer. So I made one:

1. I took 600 science questions from ARC-Challenge, a well-known test, and split them at random into two halves.
2. I trained a small model (Pythia-160M) on the first half, word for word, mixed in with ordinary text. It saw each question 4 times. It never saw the second half.
3. I picked the version whose test score (30%) was close to that of an honest, more capable model (33%). Now you can't tell them apart by score, which is exactly the hard case.

If my detector works, it should tell the seen questions from the unseen ones in the cheating model. In the honest models it should find *nothing*, because there's nothing to find.

## What I found

The score below answers this question: pick one question the model saw and one it didn't, and how often does the detector rank the right one as more suspicious? Guessing gets 50%.

| Clue | Honest small model | Honest bigger model | The cheater |
|---|---|---|---|
| Changed layout | 50% | 48% | **85%** |
| Nothing surprises it (hardest words) | 55% | 53% | **99.9%** |
| Less surprised than a smaller model | 50% | 51% | **99%** |
| Finish the question | 54% | 53% | 62% |
| Sticks to the same letter | 52% | 49% | 45% |

![Changing the layout exposes the cheater but not the honest models](results/figures/01_simple.png)

**It catches the cheater and leaves the honest models alone.** On both honest models, every clue stays close to 50%, as it should.

**More cheating gives a stronger signal.** When the model saw each question 2, 4 and 8 times, the layout clue went from 66% to 85% to 97%.

**The best clue on paper isn't the most useful one.** "Nothing surprises it" is nearly perfect, but it only *ranks* questions. You need some questions you know are clean to compare with, and in real life you don't have those. The layout score works without them. Two very different honest models both scored about 0.04, while the cheater scored 0.26. So the weaker clue is the one I'd use on a real model.

**One clue failed.** I expected a cheater to stick to the letter it had memorised, like always answering C. But these small models can't really do lettered questions at all, so there was no habit to catch.

I also searched two big public text collections for the test questions. In Dolma, which some models are trained on, about **1 in 7** of the questions appears word for word. In the Pile, which Pythia learned from, it was only about 1 in 77. That's how I know my "honest" small model really was honest.

## Try it yourself

```bash
git clone https://github.com/ralegionc/benchmark-contamination-detector
cd benchmark-contamination-detector
pip install -r requirements.txt
bash run_all.sh
```

This runs everything on a normal computer, with no graphics card. Training the cheater and scoring the models takes a couple of hours. If you just want to look, the results are already in [results/report.md](results/report.md).

## What it can't do

- **I tested one benchmark and small models.** I don't know yet whether it works as well on the big ones people use.
- **My cheater cheated hard.** It saw the questions late in training and close together. Real leaks are usually weaker and more spread out.
- **It could miss a messy leak.** If a model had read the questions in many different layouts, changing the layout wouldn't surprise it.
- **It partly notices the test's style.** After training, the cheater's score went up even on questions it had never seen, because it had got used to the layout. So a high score for a whole model means "it has seen text like this test", not "it memorised every question".

## Finding your way around the code

| File | What it does |
|---|---|
| `src/contamdet/render.py` | Makes the changed versions of each question |
| `src/contamdet/scoring.py` | Measures how surprised the model is |
| `src/contamdet/signals.py` | Calculates every clue for each question |
| `src/contamdet/metrics.py` | Turns clues into the percentages above |
| `scripts/` | The steps in order, numbered 01 to 05 |
| `tests/` | 47 checks, mostly that the changed versions really mean the same thing |

Start with `render.py`. The whole idea depends on changing how a question looks without changing what it means.

## Want the details?

The [technical write-up](docs/TECHNICAL.md) has the confidence ranges, the full method and the lessons learned along the way.
