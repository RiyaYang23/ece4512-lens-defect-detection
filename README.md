# Residual-Guided Morphological Enhancement for YOLO-Based Small Defect Detection in Transparent Lenses

## Project Overview

This project detects weak, small defects in transparent lenses by combining a traditional image-processing pipeline with YOLOv8n. The preprocessing stages enhance subtle defect responses without changing the YOLO network architecture. All stages preserve the original image dimensions, filenames, dataset split, and normalized YOLO annotation coordinates.

## Method

The final pipeline consists of:

1. **Lens region extraction:** detect the lens, create lens and eroded inner masks, and retain full-frame geometry.
2. **Mask-aware background estimation:** estimate smooth background illumination only within the valid lens region.
3. **Residual extraction and denoising:** combine multiscale bright residual and local-texture responses, suppress boundary/fixture artifacts, and retain the clean defect response.
4. **Defect seed generation:** use connected hysteresis thresholding inside the inner lens mask.
5. **Controlled morphological dilation:** apply an elliptical 5-pixel kernel for one, two, or three iterations.
6. **Full-size enhancement:** fuse the dilated response into LAB luminance while preserving the source frame and coordinates.
7. **Detection:** train an unmodified YOLOv8n detector from COCO-pretrained `yolov8n.pt` weights.

## Dataset

The submitted dataset contains 230 images in a fixed split: 179 training images, 46 validation images, and 5 test images. Its six classes, in the original ID order, are:

0. `bubble`
1. `crack`
2. `dots`
3. `number`
4. `other-defect`
5. `scratch`

A static recount of the 230 submitted label files found **3,190 valid, non-duplicate annotation rows**. The project brief cited 3,185 annotated defects, but that value could not be reconciled with the actual labels; no labels were edited to force the earlier count.

## Repository Structure

```text
.
├── preprocessing/
│   ├── scripts/          # Stage 1, Stage 2, and Stage 3 entry points
│   ├── src/              # Preprocessing algorithms and dataset utilities
│   └── configs/          # Final portable preprocessing configurations
├── yolo/
│   ├── scripts/          # Final YOLOv8n training entry and helper module
│   └── configs/          # Three training configs and three data YAML files
├── data/
│   └── raw/              # Original train/valid/test images, labels, and attribution
├── results/              # Exactly three submitted full-training results.csv files
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 was used for the recorded runs. From the repository root:

```bash
pip install -r requirements.txt
```

The recorded YOLO environment used Ultralytics 8.4.90 and CUDA-enabled PyTorch. Install the PyTorch build appropriate for the local CUDA driver when GPU training is required.

## Preprocessing

Run the commands from the repository root and in this order:

```bash
python preprocessing/scripts/run_stage1_roi_geometry.py --config preprocessing/configs/stage1_roi_geometry.yaml
python preprocessing/scripts/run_stage2_defect_response.py --config preprocessing/configs/stage2_defect_response.yaml
python preprocessing/scripts/run_stage3_morphology_grid.py --config preprocessing/configs/stage3_morphology_grid.yaml
```

Generated Stage 1, Stage 2, and Stage 3 outputs are not included in this repository because of their storage size. Stage 1 writes the lens and inner masks consumed by Stage 2. Stage 2 writes the clean response images, index, and summary consumed by Stage 3. Stage 3 generates `data/yolo_inputs/k5_i1`, `data/yolo_inputs/k5_i2`, and `data/yolo_inputs/k5_i3`; its default non-overwrite behavior preserves any existing generated training inputs.

## YOLO Training

Run each final configuration separately from the repository root:

```bash
python yolo/scripts/train_yolo.py --config yolo/configs/train_k5_i1.yaml
python yolo/scripts/train_yolo.py --config yolo/configs/train_k5_i2.yaml
python yolo/scripts/train_yolo.py --config yolo/configs/train_k5_i3.yaml
```

Ultralytics downloads the official COCO-pretrained `yolov8n.pt` file when it is not already present. New run artifacts are written under `training_outputs/<configuration>/`; the submitted CSV files under `results/` are not overwritten.

## Experimental Settings

The three submitted CSV files and their source `args.yaml` files were cross-checked against the training logs. Their actual full-training settings are:

- Model: YOLOv8n, initialized from COCO-pretrained `yolov8n.pt`
- Epochs: 100
- Image size: 2048
- Batch size: **2**
- Device: CUDA device 0
- Workers: 0
- Seed: 42
- Dataset: fixed train/valid/test split with unchanged annotations

The project brief requested batch size 4, but all three formal k5 runs record `batch=2` in both `args.yaml` and the trainer log. The portable training configs therefore retain batch size 2 so that they match the submitted results instead of fabricating a different experiment.

## Submitted Results

The table reports the row with the highest validation mAP50:95 in each 100-epoch `results.csv`. F1 is calculated as the harmonic mean of the recorded precision and recall at that row.

| Configuration | Best epoch | Precision | Recall | F1 | mAP50 | mAP50:95 |
|---|---:|---:|---:|---:|---:|---:|
| k5_i1 | 89 | 0.42213 | 0.43370 | 0.42784 | 0.38365 | 0.16056 |
| k5_i2 | 90 | 0.50272 | 0.42897 | 0.46293 | 0.42324 | 0.16300 |
| k5_i3 | 59 | 0.63989 | 0.29881 | 0.40738 | 0.36801 | 0.16126 |

## Notes

- Only the three final full-training CSV files are included.
- Generated preprocessing outputs, processed YOLO training inputs, model weights, training plots, visualization scripts, debug outputs, diagnostic images, caches, baseline runs, screening runs, and intermediate experiments are intentionally excluded.
- The original image dimensions and YOLO annotation coordinates are preserved throughout preprocessing.
- The submitted CSV files are retained as records of the three completed full-training runs. Their historical processed image inputs are not included in this repository.
- The historical k5_i1 training input differed at the file-content level from a later regenerated k5_i1 output. The current Stage 3 implementation therefore cannot be guaranteed to reproduce that historical variant byte-for-byte.

## Reproducibility

Run all commands from the repository root. Preprocessing paths are derived from each script or configuration location; no username, drive letter, or machine-specific absolute path is required. Stage outputs default to `data/stage1_output`, `data/stage2_output`, and `data/yolo_inputs`. New YOLO runs default to `training_outputs/k5_i1`, `training_outputs/k5_i2`, or `training_outputs/k5_i3`.

Reproducing the workflow requires running all three preprocessing stages before starting YOLO training. The generated k5_i2 and k5_i3 inputs follow the submitted configurations, but the regenerated k5_i1 input cannot be proven to match the historical training input byte-for-byte. Treat the submitted CSV files as records of the original completed runs rather than guaranteed outputs of a fresh rerun.

## Dataset Attribution

The dataset was exported from the Roboflow Universe project [lens defects](https://universe.roboflow.com/zixins-workspace-vf4s4/lens-defects-kki0w-uaoyo). The supplied dataset metadata identifies the license as **CC BY 4.0** and attributes the dataset to a Roboflow user. The original `README.dataset.txt` and `README.roboflow.txt` files are retained under `data/raw/`.
