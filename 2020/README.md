# The 2020 notebooks

The first version of this project, kept as it was. The 2026 rebuild is [one folder up](../README.md).

Notebooks and scripts from working through image classification with TensorFlow and Keras, from a first sequential network up to transfer learning on chest X-rays.

## What's inside

| File | What it covers |
|---|---|
| `theoretical_drug_test.py` | A first sequential network on synthetic data, plus saving and loading a model |
| `dogs_and_cats.ipynb` | A small CNN from scratch (overfits, about 63% validation accuracy), then a frozen VGG16 with a new head (98 of 100 test images right) |
| `pneumonia_detector.ipynb` | Classifying chest X-rays as healthy, viral pneumonia or bacterial pneumonia, comparing VGG16 with GoogLeNet |
| `googlenet_pneumo.ipynb` | The GoogLeNet (Inception v1, with auxiliary classifiers) half of the pneumonia task as a standalone notebook |
| `googlenet_test.ipynb` | A CIFAR-10 sanity check of the Inception v1 implementation |

Each notebook opens with a short explanation of what it does and what came out of it.

## Data

The datasets are not in the repo. Download them from Kaggle:

- Chest X-rays: [Bacterial / Viral Pneumonia / Normal](https://www.kaggle.com/kostasdiamantaras/chest-xrays-bacterial-viral-pneumonia-normal?select=labels_train.csv)
- Cats and dogs: [Dogs vs. Cats Redux](https://www.kaggle.com/c/dogs-vs-cats-redux-kernels-edition/data?select=train.zip)

## Setup

Written in 2020 on Windows with Python 3.8.

1. Create a [virtual environment](https://docs.python.org/3/library/venv.html) (`run_venv.bat` activates it).
2. Install [TensorFlow](https://www.tensorflow.org/install/pip#virtual-environment-install) and [JupyterLab](https://jupyter.org/install).
3. For GPU training: CUDA Toolkit 10.1 and cuDNN 7.6.5.

**GPU note:** if TensorFlow cannot find the CUDA DLLs even with `PATH` set, copying them into `Windows\System32` works as a last resort.
