# Pneumonia X-rays

Is a child's chest X-ray healthy, bacterial pneumonia or viral pneumonia? I first tried this in 2020 with
TensorFlow, while learning image classification. This is the 2026 rebuild in PyTorch. The original notebooks are
in [`2020/`](2020/).

It is a learning project, not a medical tool, and no doctor has reviewed it.

## Results

| Model | Validation (789 X-rays) | Official test set (624 X-rays) |
|---|---|---|
| ConvNeXt-Nano, first version | 76.6% | 92.6% |
| **ConvNeXt-Nano, retrained to ignore corners (final)** | **74.8%** | **90.7%** (95% range 87.2 to 93.9) |

The two columns belong together. The test set seems to be easier: a generic image model with a simple classifier on
top shows a similar jump. The validation score is the more cautious guide to new X-rays.

The final model on the test set:

| Actual | Called bacterial | Called healthy | Called viral |
|---|---|---|---|
| Bacterial | **223** | 3 | 16 |
| Healthy | 1 | **208** | 25 |
| Viral | 13 | 0 | **135** |

- Telling sick from healthy is the strong part: 387 of 390 sick children found, though 26 of 234 healthy ones were called sick.
- Telling bacterial from viral is the weak part: on validation it finds 68% of bacterial and 66% of viral cases.
- Validation is 15% of the training patients, with no patient number shared with training. It was also used to pick the best epoch.
- Each version was scored on the test set once, and the final one was chosen before its test score was known.
- The best saved 2020 run got 121 of 150 right (81%), on different images, so it can't be compared directly.

## Why the final model scores lower

Heat maps showed the first version glowing on the corners of the image, where the "R" marker often sits. So I
retrained it with corners and edges randomly replaced, which makes them useless as clues. On validation:

| | First version | Final |
|---|---|---|
| "Viral" answers with a glowing top-left corner | 54% | 2% |
| "Sick" answers with any glowing corner | 48% | 24% |
| Pull on the answer when corners are swapped with another X-ray's | +0.019 | +0.007 |

That cost a little accuracy: 12 fewer right out of 624 on the test set. It isn't fully fixed either. Healthy X-rays
still often light up around the neck and collarbones.

A heat map shows what the model uses, not where the disease is. `check_maps.py` tests the maps by hiding what they
mark and watching whether the answer changes.

## Files

| File | What it does |
|---|---|
| `prepare.py` | Indexes the X-rays and makes small copies |
| `common.py` | Data split, augmentation, models and scoring |
| `train.py` | Trains a model; `--cover` replaces corners and edges |
| `evaluate.py` | Picks the best model on validation, then scores it on the test set |
| `explain.py` | Makes the heat maps |
| `check_corners.py` | Measures how much a model leans on the corners |
| `check_maps.py` | Tests whether the heat maps point at what the model really uses |
| `figure.py` | Draws random test X-rays next to their heat maps |

## Run it

You need Python 3.12 and `ChestXRay2017.zip` (1.2 GB) from the dataset page below. Unpack it so that you have
`data/raw/chest_xray/`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python prepare.py

# first version, then the final one
.venv/bin/python train.py convnext --epochs 8 --batch 16
.venv/bin/python train.py convnext --epochs 8 --batch 16 --cover --out convnext-cover

.venv/bin/python check_maps.py
.venv/bin/python check_corners.py convnext convnext-cover
.venv/bin/python evaluate.py convnext-cover
.venv/bin/python figure.py convnext-cover
```

It was built on an M2 Mac with 8 GB of memory, where a batch of 16 is about the limit. It uses an Apple GPU if there
is one and the CPU otherwise. The X-rays, the trained weights and the heat map pictures are not in the repo.

## Data

Kermany, Zhang and Goldbaum (2018), *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for
Classification*, Mendeley Data, v2, [doi:10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), CC BY 4.0.
