# Pneumonia X-rays

Is a child's chest X-ray healthy, bacterial pneumonia or viral pneumonia? I first tried this in 2020 with
TensorFlow, while learning image classification. This is the 2026 rebuild in PyTorch. The original notebooks are
in [`2020/`](2020/).

It is a learning project, not a medical tool, and no doctor has reviewed it.

## Results

| Model | Validation (789 X-rays) | Official test set (624 X-rays) |
|---|---|---|
| ConvNeXt-Nano | 76.6% | 92.6% |
| ConvNeXt-Nano, retrained to ignore corners | 74.8% | 90.7% |
| **RAD-DINO with a small classifier (final)** | **80.5%** (95% range 75.9 to 84.8) | **91.7%** (95% range 88.5 to 94.2) |

The steadiest number is a third one: over all 5,206 training X-rays, with every child judged by a classifier that never
saw them, the final model gets **84.3%** (82.9 to 85.7). Its validation score comes from the same 5-fold test. The settings
were picked on these X-rays too, so both may be slightly flattering.

- **The gain on validation is real:** 5.7 points over the corner-proof ConvNeXt on the same X-rays (range 3.0 to 8.5).
- **The gain on the test set may be chance.** The test set is also not a fair sample: its bacterial cases all come from
  patients 78 to 175, for example, and it has none of the late-numbered bacterial cases, which the models find hardest.
- **The final model's test score is not a blind one.** See "The mistake the test set caught" below.

The final model on the test set:

| Actual | Called bacterial | Called healthy | Called viral |
|---|---|---|---|
| Bacterial | **239** | 1 | 2 |
| Healthy | 1 | **205** | 28 |
| Viral | 19 | 1 | **128** |

- Telling sick from healthy is the strong part: 388 of 390 sick children found, though 29 of 234 healthy ones were called sick.
- Telling bacterial from viral is the weak part: 80.7% right in the 5-fold test.
- The best saved 2020 run got 121 of 150 right (81%), on different images, so it can't be compared directly.

## How the final model works

[RAD-DINO](https://huggingface.co/microsoft/rad-dino) is a network that Microsoft trained on 882,775 chest X-rays from five
collections, none of them this one. It stays frozen here and turns each X-ray into 2,304 numbers. A small classifier (an SVM)
learns the three answers from those. The whole thing runs on a laptop.

## Two shortcuts it had to unlearn

**Corners.** Heat maps showed the first ConvNeXt glowing on the corners of the image, where the "R" marker often sits.
Training with corners and edges covered fixed most of that. In the final model, swapping all four corners with another X-ray's
changes 1.7% of the answers.

**Framing: the mistake the test set caught.** The first RAD-DINO version looked great in the 5-fold test (85.5%, with 99% of
healthy children cleared), then scored only 85.1% on the test set, because it called 71 of 234 healthy children sick. Training
X-rays showed why. When the top and bottom of the same healthy X-rays were trimmed, it cleared only 44% of them: it was partly
judging how the picture was framed. Training on extra copies with random framing raised that to 93%.

The fix was chosen on training X-rays only, but the first test score is what sent me looking, so 91.7% is a second look at the
test set and not a blind result.

| Final model, held-out training patients | Healthy cleared | Sick found |
|---|---|---|
| As is | 97.7% | 98.3% |
| Corners swapped with another X-ray's | 97.7% | 99.0% |
| Top and bottom trimmed | 93.0% | 99.7% |
| Sides trimmed | 99.0% | 98.0% |
| Zoomed in | 95.7% | 99.3% |

## What didn't help

- Fine-tuning a medical network end to end, strongly or gently (tried on one fold): no better than leaving it frozen.
- Combining three medical models: at most half a point.
- Keeping the chest's true proportions instead of squashing the picture to a square.
- More data probably wouldn't do much either: going from 10% to 100% of the children added about 3 points.

Three different medical models got the same 531 of the 5,206 X-rays wrong, and in 508 of those they agreed on the same other
answer. That suggests the limit is in the pictures and their labels more than in the model.

## Heat maps

A heat map shows what the model uses, not where the disease is. Each method was tested by hiding what it marks and checking
that the answer weakens more than when the centre of the chest or random spots are hidden. The final model's maps still show
small spots in the top corners of some healthy X-rays.

## Files

| File | What it does |
|---|---|
| `prepare.py` | Indexes the X-rays and makes small copies |
| `foundation.py` | **The final model:** features, 5-fold test, framing and corner checks, training, test, heat maps |
| `common.py` | Data split, augmentation, ConvNeXt and scoring |
| `train.py`, `evaluate.py` | Train and score the ConvNeXt versions |
| `explain.py`, `check_maps.py`, `check_corners.py` | Heat maps for the ConvNeXt versions, and the tests of them |
| `figure.py` | Draws random test X-rays next to their heat maps |

## Run it

You need Python 3.12 and `ChestXRay2017.zip` (1.2 GB) from the dataset page below. Unpack it so that you have
`data/raw/chest_xray/`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python prepare.py

# the final model; downloads RAD-DINO (346 MB) the first time
.venv/bin/python foundation.py features
.venv/bin/python foundation.py cv
.venv/bin/python foundation.py check
.venv/bin/python foundation.py fit
.venv/bin/python foundation.py test
.venv/bin/python figure.py foundation

# the two earlier versions
.venv/bin/python train.py convnext --epochs 8 --batch 16
.venv/bin/python train.py convnext --epochs 8 --batch 16 --cover --out convnext-cover
.venv/bin/python check_maps.py
.venv/bin/python check_corners.py convnext convnext-cover
.venv/bin/python evaluate.py convnext-cover
```

It was built on an M2 Mac with 8 GB of memory, where `features` takes about 30 minutes. It uses an Apple GPU if there is one
and the CPU otherwise. The X-rays, the trained weights and the heat map pictures are not in the repo.

## Data

Kermany, Zhang and Goldbaum (2018), *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
Classification*, Mendeley Data, v2, [doi:10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), CC BY 4.0.

RAD-DINO: Pérez-García et al., [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino), MIT licence.
