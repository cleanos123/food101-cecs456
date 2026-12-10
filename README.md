# Food-101 (20 classes): From-Scratch CNN vs. Transfer Learning

CECS 456 Machine Learning, Project 4. We classify food photos from a 20-class subset of
Food-101 and compare a CNN trained from scratch with an ImageNet-pretrained ResNet-50
fine-tuned on the same split.

**Author:** Carlos Leanos (individual project). I designed, implemented and trained both
models (the from-scratch CNN, `--model scratch`, and the ResNet-50 transfer model,
`--model resnet50`) and wrote all code in this repository.

## Classes

20 classes, chosen to include seven groups of visually similar dishes plus five distinct
"control" classes (defined in `src/classes.py`):

| Similar group | Classes |
|---|---|
| beef cuts | steak, filet_mignon, prime_rib |
| noodle soups | ramen, pho |
| spaghetti | spaghetti_bolognese, spaghetti_carbonara |
| chocolate desserts | chocolate_cake, chocolate_mousse |
| dumplings | dumplings, gyoza |
| raw fish | sushi, sashimi |
| breakfast griddle | pancakes, waffles |
| _distinct_ | pizza, hamburger, french_fries, ice_cream, caesar_salad |

## Data split

* **Test:** the official Food-101 test list, 250 images per class (5,000 total). The dataset
  authors manually cleaned the test images; the training images were intentionally left with
  some label noise.
* **Train / validation:** the official training list (750 per class), split 80/20 per class
  with seed 42. Before splitting, `prepare_data.py` removes exact duplicates (MD5) and
  near-duplicates (identical 64-bit difference hash) so that no image appears in two splits;
  a test image always wins. Removed files are listed in `splits/removed_duplicates.csv`.
* The split lists are saved in `splits/train.csv`, `splits/val.csv`, `splits/test.csv` and
  committed, so every model and every re-run uses the identical split. Per-class counts are
  in `splits/summary.json`.

## Setup

Python 3.10+ and a CUDA GPU are recommended (Google Colab's free T4 works).

```bash
git clone https://github.com/cleanos123/food101-cecs456.git
cd food101-cecs456
pip install -r requirements.txt
```

## Getting the data

**Option A (automatic):** downloads Food-101 (~5 GB) from the official source via torchvision.

```bash
python prepare_data.py --download --food101-root data/raw
```

**Option B (Kaggle):** download the Food-101 dataset from the Kaggle link in the course project
list, unzip it anywhere, and point the script at it. It searches inside that folder for
`images/` (and `meta/`).

```bash
python prepare_data.py --food101-root /path/to/unzipped/food-101
```

Either way, the script writes resized copies (short side 256 px) of the 20 classes to
`data/food20/{train,val,test}/` and prints the number of images per class and split.
If `splits/*.csv` already exist, they are reused, so you get our exact split.

## Training

```bash
python train.py --model scratch     # from-scratch CNN, 40 epochs
python train.py --model resnet50    # ResNet-50 transfer learning, 15 epochs
```

If a session disconnects, re-run the same command with `--resume`. Each run folder
(`runs/<model>/`) contains `history.csv` (per-epoch train/validation loss, accuracy and
macro-F1), `config.json` (every setting, hardware, training time) and `best.pt`, the
checkpoint with the highest **validation** macro-F1. The test set is never used for model
selection.

| Setting | From-scratch CNN | ResNet-50 transfer |
|---|---|---|
| Initialization | Kaiming (random) | ImageNet-1k pretrained (torchvision `IMAGENET1K_V2`) |
| Parameters | 4.7 M | 23.5 M |
| Epochs | 40 | 15 (first 2 train only the new head; backbone frozen) |
| Optimizer | AdamW, LR 2e-3, weight decay 0.05 | AdamW, head LR 1e-3, backbone LR 1e-4, weight decay 0.01 |
| LR schedule | linear warm-up (2 epochs) + cosine decay | linear warm-up (1 epoch) + cosine decay |
| Loss | cross-entropy, label smoothing 0.1 | same |
| Input / batch | 224×224, batch 64, mixed precision on GPU | same |
| Augmentation | random resized crop (35–100%), horizontal flip, TrivialAugmentWide, random erasing | same |
| Evaluation transform | resize to 256, center crop 224 | same |

Other options: `--model efficientnet_b0` or `resnet18` (other pretrained backbones),
`--no-pretrained` (same architecture, random init: shows how much pretraining contributes),
`--aug standard|none` (augmentation ablation). Run `python train.py -h` for every flag.

## Evaluation and comparison

```bash
python evaluate.py --run runs/scratch
python evaluate.py --run runs/resnet50
python compare.py --runs runs/scratch runs/resnet50
```

`evaluate.py` writes to `runs/<model>/eval/`: `metrics.json` (accuracy, macro-F1, macro
precision/recall, top-5 accuracy, inference time), `per_class.csv`, `confusion_matrix.csv/.png`,
`top_confusions.csv`, `predictions.csv`, `examples_correct.png` and `examples_incorrect.png`.

`compare.py` writes to `results/`: `comparison.md/.csv` (both models side by side),
`learning_curves.png`, `per_class_f1.png` and `similar_groups.md/.csv` (accuracy and
within-group confusion for each group of similar dishes).

To run everything in one go: `bash run_all.sh` (or `bash run_all.sh /path/to/food-101`).
On Colab, open `colab_run.ipynb`.

## Reproducibility

All randomness (split, initialization, augmentation, data order) is seeded with `--seed 42`.
GPU kernels are not bit-for-bit deterministic by default, so re-runs can differ slightly
in the last decimal places; add `--deterministic` for exact cuDNN reproducibility at some
speed cost. Trained checkpoints are not stored in git (ResNet-50 is ~95 MB); they are
available at: not included in the repository; rerun train.py to reproduce them.

## Repository layout

```
prepare_data.py   class subset, duplicate removal, split, resized copies
train.py          training loop for any model (history, checkpoints, config)
evaluate.py       test metrics, confusion matrix, example predictions
compare.py        side-by-side table, learning curves, per-class F1, similar-group analysis
run_all.sh        full pipeline
colab_run.ipynb   the same pipeline on Google Colab
src/classes.py    the 20 classes and similar-dish groups
src/data.py       dataset and transforms (shared by all models)
src/models.py     ScratchCNN and TransferNet
src/engine.py     train / predict loops, LR schedule, seeding
src/plotting.py   figure style
splits/           committed split lists and duplicate report
```

## References

* L. Bossard, M. Guillaumin, L. Van Gool. "Food-101: Mining Discriminative Components with
  Random Forests." ECCV 2014. Dataset: https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/
* K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image Recognition." CVPR 2016.
* K. Simonyan, A. Zisserman. "Very Deep Convolutional Networks for Large-Scale Image
  Recognition." ICLR 2015 (the from-scratch CNN uses VGG-style 3×3 conv blocks).
* S. Ioffe, C. Szegedy. "Batch Normalization." ICML 2015.
* S. G. Müller, F. Hutter. "TrivialAugment: Tuning-free Yet State-of-the-Art Data
  Augmentation." ICCV 2021.
* I. Loshchilov, F. Hutter. "Decoupled Weight Decay Regularization" (AdamW). ICLR 2019.
* PyTorch and torchvision (pretrained ResNet-50 weights): https://pytorch.org/vision/stable/models.html
