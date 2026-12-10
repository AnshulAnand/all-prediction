> Historical Phase 1 teaching notes. The original binary architecture and numerical results below describe that experiment. For current Grad-CAM, CNN comparison and implemented hierarchical subtype classification, use [the current technical guide](14_HIERARCHICAL_CLASSIFICATION.md) and [versioned results](../report_assets_v2/FINAL_RESULTS.md). Statements about future work below are historical, not current completion status.

# Project overview — what to say and what exists

**Project:** Deep Learning-Based Detection of Acute Lymphoblastic Leukemia from Microscopic Blood Smear Images. **Status:** Phase 1 is implemented and has a saved, measured run. Phases 2 and 3 are plans. This is an academic computer-aided **image-screening** prototype, not a patient diagnosis system.

## Problem and input/output

Acute lymphoblastic leukemia (ALL) is a rapidly growing blood cancer involving an excess of immature white blood cells called lymphoblasts in blood and bone marrow ([National Cancer Institute definition](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/all)). The project's narrower computational problem is to distinguish dataset-labeled **benign microscopic cell images** from images labeled as **ALL**. It does not examine all clinical evidence needed to diagnose a patient.

Input: one JPG/JPEG/PNG microscopic image. Output: a binary label (`Benign` or `ALL`), its softmax confidence, and both class probabilities. The present command-line predictor returns JSON. A graphical upload interface and Grad-CAM image are **not** current outputs.

The four source folders are intentionally collapsed into two training labels:

| Source folder | Images in saved manifest | Binary label | Model class |
|---|---:|---:|---|
| `Benign` | 504 | 0 | Benign |
| `Early` | 985 | 1 | ALL |
| `Pre` | 963 | 1 | ALL |
| `Pro` | 804 | 1 | ALL |

The research question and code are binary; the model does **not** distinguish Early, Pre, and Pro. The source folder is retained in the split CSV for counts and stratification. See [`src/config.py`](../src/config.py) and [`src/dataset.py`](../src/dataset.py).

## Implemented high-level workflow

```text
External Original/ image folders (3,256 files)
  → verify readable images; map folders to Benign/ALL
  → seed-42, source-folder-stratified image split (70/15/15)
  → RGB conversion, resize/crop, tensor, ImageNet normalization
  → ImageNet-pretrained torchvision EfficientNet-B0 with two-output head
  → train classifier parameters; select checkpoint by validation loss
  → evaluate 489 held-out images; save metrics and figures
  → load checkpoint for independent single-image prediction
```

This uses Python, PyTorch, torchvision, Pillow, pandas, NumPy, scikit-learn, Matplotlib, and Jupyter Notebook. Training and the saved evaluation ran on **CPU**. Source logic lives in `src/`; [`main.py`](../main.py) is the CLI; the [notebook](../notebooks/01_efficientnet_experiment.ipynb) displays the experiment.

## Current completion versus future work

**Done:** Original-image discovery, binary mapping, split manifest, DataLoaders, conservative training augmentation, EfficientNet-B0 head training, best checkpoint, held-out metrics, plots, notebook, and single-image CLI inference. The saved experiment ran **3 epochs** and selected epoch **3**. The code's default for a *new* run is 10 epochs; that is not the completed run length.

**Not done:** patient-wise splitting, fine-tuning later EfficientNet blocks, segmented-image experiment, custom CNN baseline, Grad-CAM, React/Next.js or FastAPI application, calibration, and clinical validation. [`app/README.md`](../app/README.md) contains a future note, not an app implementation.

## 30-second presentation explanation

> “This is an academic image-screening prototype for classifying microscopic blood-smear images as Benign or ALL. I mapped the Early, Pre, and Pro folders to the ALL class, then trained a two-output head on ImageNet-pretrained EfficientNet-B0 using the original images. I saved the model with the lowest validation loss and evaluated it on 489 held-out images. It achieved 98.57% image-level accuracy and 99.76% ALL recall, with one ALL image missed. The next phases are an upload interface with Grad-CAM and a comparison with a simple CNN. The current result is not a clinical or patient-level diagnosis.”

## Two-minute viva explanation

> “The project's goal is computer-aided screening of *individual cell images*. The source data is outside the repository under `Original/`, with 504 Benign images and 2,752 images across Early, Pre, and Pro. Because Phase 1 asks only Benign versus ALL, the latter three source folders share label 1, while Benign is label 0. We retain the source folder for exploration and stratify by it when making a fixed-seed 70/15/15 image-level split: 2,279 train, 488 validation, and 489 test images.
>
> Each image is converted to RGB and normalized for an ImageNet-pretrained EfficientNet-B0. Training adds small crops, flips, and rotations; validation and test transforms are deterministic. I use torchvision's pretrained model rather than implementing EfficientNet. The feature-layer *parameters* are frozen and the final classifier is replaced with a two-output layer. Unweighted cross-entropy measures error, and AdamW with learning rate 0.001 updates trainable classifier parameters. The completed CPU run used batch size 16 and three epochs. After every epoch, validation loss determines whether to replace the best checkpoint; epoch 3 was saved.
>
> The held-out image test produced 98.57% accuracy, 98.57% ALL precision, 99.76% ALL recall, and 99.16% ALL F1. The confusion matrix has 69 correctly predicted Benign images, 413 correctly predicted ALL images, six false positives, and one false negative. A CLI can load the checkpoint and return a class plus softmax confidence for a new image. Phase 2 will add an interface and Grad-CAM; Phase 3 will compare a basic CNN on the same split. The main limitation is that the filenames provide no reliable patient ID: images from one patient could cross splits, so these test results may be optimistic and must not be called clinical accuracy.”

## What the repository cannot establish

The repository does not contain patient identity metadata, a patient-wise evaluation, external validation, class-confidence calibration, or evidence that the prototype improves clinical decisions. The dataset is referenced by local absolute paths and is **not** checked into Git.
