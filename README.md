# Satellite Image Classification

Classifying satellite images into 4 classes: **cloudy, desert, green_area, water**. I built two CNNs from scratch in PyTorch, a small VGG-style network and a custom Inception-style network. Then I spent most of the time figuring out what actually helps on a dataset this small.

Dataset: [Satellite Image Classification on Kaggle](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification)

## Results

| Model | Notebook | Val acc | Test acc |
|---|---|---|---|
| MiniVGG (3 conv blocks + BatchNorm, AdamW, OneCycleLR) | `VGGHybrid.ipynb` | 98.32% | **98.05%** |
| Custom Inception (BN stem, 3 inception modules) | `Inception.ipynb` | 97.73% | 96.63% |

The smaller, simpler model won.

Per-class test results for MiniVGG:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| cloudy | 0.955 | 0.993 | 0.974 |
| water | 0.980 | 0.987 | 0.983 |
| green_area | 1.000 | 0.973 | 0.987 |
| desert | 0.991 | 0.965 | 0.978 |

The Inception model had the most trouble with water (0.933 recall). Green_area had the most false positives (0.938 precision).

## Data

- 5,631 images: 1,500 each for cloudy, water and green_area, and 1,131 for desert
- Stratified split with `random_state=42`: 4,053 train / 1,014 val / 564 test
- Images resized to 224×224 for VGG and 256×256 for Inception, normalized with ImageNet mean/std

## What I tried (VGG notebook)

| Attempt | Result | Notes |
|---|---|---|
| Full VGG16 from scratch | — | About 1 hour per epoch. Way too big for this. |
| Pretrained VGG16, frozen features | — | Faster, but still overkill. Overfits a small dataset and leaves little room to customize. |
| MiniVGG, 2 blocks (32→64 channels), no BN | 91.52% val | First working version, about 6 min/epoch |
| + gradient clipping | 91.52% val | No difference, because the network isn't deep enough to need it |
| + BatchNorm + AdamW | 92.21% val / 90.43% test | |
| + OneCycleLR scheduler | 94.58% val | 7–8 min/epoch |
| **3 blocks (32→64→128) + BN + AdamW + OneCycleLR** | **98.32% val / 98.05% test** | Final model, 5–6 min/epoch |
| Same model + data augmentation (light or aggressive) | 93.79% val / 90.78% test | Worse than no augmentation |

Some notes on these runs:
- The extra conv block made the biggest difference. Going from 2 to 3 blocks took the model from about 94% to 98%.
- OneCycleLR worked well. Validation accuracy dipped hard at epoch 3 (78.5%), then climbed steadily as the learning rate came down.
- Augmentation didn't help. Flips, rotations and color jitter all lowered accuracy. My guess is that color matters a lot for telling these classes apart, and the 4 classes are already easy to separate without it.
- I used `AvgPool2d(4)` instead of `AdaptiveAvgPool2d((7,7))` because the adaptive version didn't work properly on MPS.

## What I tried (Inception notebook)

| Attempt | Result | Notes |
|---|---|---|
| Original GoogLeNet-style module with 5×5 branch | — | Too slow |
| 7×7 stride-2 stem (aggressive early downsampling) | 52.47% val | Throws away too much detail early on |
| **BN everywhere, 3×3 stem, two 3×3 convs instead of 5×5** | **97.73% val / 96.63% test** | Final model |
| + auxiliary classifier | 97.04% val / 93.26% test | Didn't help at this depth |
| + Squeeze-and-Excitation blocks + aux classifier | 96.25% val / 93.26% test | Not worth the extra complexity |

Validation accuracy for the final Inception model jumped around a lot between epochs (anywhere from 70% to 97%). That's another reason I'd go with the MiniVGG, which trained much more smoothly.

## Running it

```bash
pip install torch torchvision scikit-learn matplotlib seaborn pandas pillow kagglehub
```

Download the dataset (the commented-out `kagglehub` cell in the notebook does this). Then put the class folders in `data/` next to the notebooks:

```
data/
  cloudy/
  desert/
  green_area/
  water/
```

Run either notebook top to bottom. The cells marked ✅ are the ones used for the final model. The others are earlier experiments I kept for comparison. The trained weights are saved as `model1.pth` (MiniVGG) and `model2.pth` (Inception), and the last cell predicts a random test image.

All the training ran on a laptop CPU, so a GPU will be a lot faster.

## Ideas for later

- Cosine annealing / OneCycleLR for the Inception model
- Bigger batch size, and more dropout in the classifier
- Lower LR with higher weight decay (`AdamW(lr=5e-4, weight_decay=0.05)`)
