<h1 align="center">AURTrack</h1>

<p align="center">
  The official implementation of the accepted paper<br>
  <strong>“AURTrack: Robust 3D Multi-Object Tracking under Uncertain and Incomplete Multi-Sensor Observations”</strong>
</p>

<p align="center">
  <a href="#i-demo-and-results">Demo &amp; results</a> ·
  <a href="#ii-installation">Installation</a> ·
  <a href="#iii-data-preparation">Data preparation</a> ·
  <a href="#iv-inference">Inference</a> ·
  <a href="#v-training">Training</a>
</p>

AURTrack is an efficient, robust framework for online 3D multi-object tracking in autonomous driving scenes.
It combines camera and LiDAR detections to maintain object identities and estimate motion even when observations are noisy or missing.

This repository includes [YOLOv12 2D detections for KITTI Car](assets/kitti_yolov12.tar.gz) and [pretrained tracker weights](weights/) for KITTI Car and all seven nuScenes tracking classes.

## I. Demo and results

### Case 1: Keeping the same ID after occlusion

![KITTI tracking comparison showing a vehicle reappearing after occlusion](assets/kitti.gif)

**KITTI 0019.** Follow the vehicle in the lower-right panel. When it reappears, AURTrack keeps ID 171 while the baseline assigns a new ID, 211.

### Case 2: Tracking through occlusion and heading errors

| KITTI 0001 · Partial occlusion | KITTI 0019 · Noisy heading |
| :---: | :---: |
| [![Vehicle boxes with and without occlusion](assets/examples/occlusion_comparison.png)](assets/examples/occlusion_comparison.png) | [![Bird’s-eye view of a heading update across three frames](assets/examples/yaw_repair_bev.png)](assets/examples/yaw_repair_bev.png) |
| AURTrack (cyan) estimates the full width of the partly hidden car. | The baseline box turns with a noisy yaw measurement. AURTrack keeps the heading stable. |

### Case 3: More accurate state estimation

**KITTI 0008 · Track 9.** Follow the same car from frame 85 to frame 89.

| Frames 84–86 · Vehicle center | Frame 89 · 3D boxes and camera view |
| :---: | :---: |
| [![Vehicle center estimates around frame 85](assets/examples/aqr_xy_03_seq0008_gt9_f85.png)](assets/examples/aqr_xy_03_seq0008_gt9_f85.png) | [![Baseline and AURTrack bounding boxes above the camera view of the target vehicle](assets/examples/teaser.png)](assets/examples/teaser.png) |
| At frame 85, the baseline’s position error is **1.64 m**. AURTrack’s error is **0.35 m**. | AURTrack’s blue box stays aligned with the dashed yellow ground truth despite a noisy yaw measurement. |

### Official test results

Both tables show results from the accepted paper. ↑ indicates higher is better and ↓ indicates lower is better.

**KITTI Tracking · Car** &nbsp; | &nbsp; VirConv + YOLOv12

| HOTA ↑ | MOTA ↑ | MOTP ↑ | FN ↓ | FP ↓ | IDSW ↓ | MT ↑ | ML ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 81.96% | 91.07% | 86.88% | 1,194 | 1,853 | 25 | 86.77% | 1.85% |

**nuScenes Tracking · All seven classes** &nbsp; | &nbsp; LargeKernel-F + Cascade

| AMOTA ↑ | AMOTP ↓ | IDS ↓ |
| ---: | ---: | ---: |
| 75.6% | 0.428 m | 158 |

## II. Installation

The examples use Python 3.10 and PyTorch 2.8.
Tracking runs on CPU. Training uses CUDA when available.

Run these commands from the project directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

<details>
<summary>Optional · Install Rerun for visualization</summary>

```bash
python -m pip install rerun-sdk==0.31.1
```

</details>

## III. Data preparation

Use precomputed 2D and 3D detections from the same split.

**Required data**

| Task | KITTI | nuScenes |
| --- | --- | --- |
| Inference | Detections, calibration, OXTS or poses, left color image filenames (`image_02`) | Detections and metadata tables for the selected split |
| Training | Training detections, calibration, OXTS or poses, tracking labels (`label_02`) | Training and validation detections and `v1.0-trainval` metadata with annotations |
| Visualization | Download the [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) dataset | Download the [nuScenes](https://www.nuscenes.org/nuscenes#download) dataset |

### KITTI detections

We include **YOLOv12** detections for KITTI Car. We thank the projects below for sharing the other KITTI detections.

| Input | Source |
| --- | --- |
| YOLOv12x · 2D | [Bundled KITTI Car detections](assets/kitti_yolov12.tar.gz) |
| VirConv · 3D | [HybridTrack data guide](https://github.com/leandro-svg/HybridTrack/blob/main/docs/create_data.md) · [Download](https://drive.google.com/drive/folders/1SrVjCsL1sT0x5h2m50UM_XXifpBD9HMD) |
| PointGNN · 3D | [EagerMOT](https://github.com/aleksandrkim61/EagerMOT) · [Download](https://drive.google.com/drive/folders/1MpAa9YErhAZNEJjIrC4Ky21YfNj2jatM) |
| RRC · 2D | [FusionTrack](https://github.com/zengwz/FusionTrack) · [Download data.zip](https://drive.google.com/file/d/1OoW3NupwGpPaXN1ajs9ObhouLxeTMFfv/view?usp=drive_link) |
| CASA · 3D | [CasTrack](https://github.com/hailanyi/3D-Multi-Object-Tracker) · [Download casa.zip](https://drive.google.com/file/d/1LaousWNTldOV1IhdcGDRM_UGi5BFWDoN/view?usp=sharing) |

For the examples below, download **VirConv** and place its per-sequence folders in
`data/kitti/train/3d/virconv/` and `data/kitti/test/3d/virconv/`.
Extract **YOLOv12** from the repository root to populate the corresponding `2d/yolo12/` folders.

```bash
tar -xzf assets/kitti_yolov12.tar.gz
```

<details>
<summary><strong>Directory layout and file formats</strong></summary>

The example uses
sequence `0001` for validation and `0000` for testing. Keep the zero padding.

```text
data/
├── KITTI/
│   ├── training/
│   │   ├── image_02/0001/000000.png
│   │   ├── calib/0001.txt
│   │   ├── oxts/0001.txt
│   │   └── label_02/0001.txt
│   └── testing/
│       ├── image_02/0000/000000.png
│       ├── calib/0000.txt
│       └── oxts/0000.txt
└── kitti/
    ├── train/
    │   ├── 3d/virconv/0001/000000.txt
    │   ├── 3d/pointgnn_eagermot/0001/data/000000.txt
    │   ├── 3d/casa/0001/000000.txt
    │   ├── 2d/yolo12/0001/000000.txt
    │   └── 2d/rrc/0001/000000.txt
    └── test/
        ├── 3d/virconv/0000/000000.txt
        └── 2d/yolo12/0000/000000.txt
```

Each 3D row uses KITTI camera labels with a score in column 16.
The 2D readers expect pixel coordinates and confidence in the first five columns:
`x1 y1 x2 y2 score`. The bundled YOLOv12 files use commas and RRC files use spaces.
For PointGNN, keep the extra `data/` directory between the sequence and frame numbers.

If you have precomputed poses, place them in `pose/0001/pose.txt` under the KITTI split root
with one 3×4 matrix per line, in frame order. Otherwise the reader uses OXTS.

</details>

### nuScenes detections

We thank the following projects for sharing their nuScenes detections. Download both inputs for the same split.

| Input | Source |
| --- | --- |
| LargeKernel3D · 3D | [Fast-Poly](https://github.com/lixiaoyu2000/FastPoly) · [Download folder](https://drive.google.com/drive/folders/1NVYs1CRqulES-Vr6oSoD3YxlkrszKuz8) |
| Cascade Mask R-CNN X101 · 2D | [EagerMOT](https://github.com/aleksandrkim61/EagerMOT) · [Download folder](https://drive.google.com/drive/folders/1MpAa9YErhAZNEJjIrC4Ky21YfNj2jatM) |

Place the nuScenes metadata in `data/nuScenes/v1.0-trainval/` or `data/nuScenes/v1.0-test/`.
Save the 3D detections as `data/nuScenes/3d/<split>.json` and the six-camera detections as
`data/nuScenes/cameras/<split>/<scene-name>.json`. Use `train`, `val`, or `test` for `<split>`.

<details>
<summary><strong>Directory layout and file formats</strong></summary>

```text
data/nuScenes/
├── v1.0-trainval/
│   ├── scene.json
│   ├── sample.json
│   ├── sample_data.json
│   └── ... other metadata tables
├── v1.0-test/
│   └── ... test metadata tables
├── 3d/
│   ├── train.json              # training only
│   ├── val.json
│   └── test.json
└── cameras/
    ├── train/scene-0001.json  # training only
    ├── val/scene-0003.json
    └── test/<scene-name>.json
```

Use a 3D detection JSON with global boxes, XY velocities, `detection_name` and `detection_score` in each `results` entry.

Each camera JSON maps sample tokens to camera sample-data tokens, then to string category IDs
and lists of `[x1, y1, x2, y2, score]`. Include all six views. Use an empty object for a view
without detections. See [the category mapping and ZIP layout](nuscenes/cascade.py).

For validation and testing, you can pass the original Cascade ZIP directly to `--det2`
instead of extracting and renaming the scene files. For training, supply detections for
all training scenes separately, including camera predictions if the archive covers only
validation and test scenes.

</details>

## IV. Inference

Run the commands from the repository root. Choose the configuration that matches your detections.

| Dataset | Detectors | Configuration |
| --- | --- | --- |
| KITTI | VirConv + YOLOv12 | `--cfg configs/kitti_virconv_yolo12.yaml` |
| KITTI | PointGNN + RRC | `--cfg configs/kitti_pointgnn_rrc.yaml` |
| nuScenes | LargeKernel3D + Cascade Mask R-CNN X101 | `--cfg configs/nuscenes.yaml` |

You can also adjust tracking and training parameters in the same YAML file.

In `val` and `test`, set `root` to the dataset directory, `det3d` and `det2` to the detection paths,
and `output` to the results directory (KITTI) or JSON file (nuScenes).
The examples use the bundled weights. To use your own checkpoint, change `weights` to its file (KITTI) or directory (nuScenes).

**KITTI** · The VirConv validation example writes [KITTI-format](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) tracks to `output/kitti/0001.txt`.

```bash
# VirConv + YOLOv12
python run_kitti.py track --cfg configs/kitti_virconv_yolo12.yaml --sequences 1

# PointGNN + RRC
python run_kitti.py track --cfg configs/kitti_pointgnn_rrc.yaml --sequences 1
```

**nuScenes** · The validation example writes tracks to `output/nuscenes.json`.

```bash
python run_nuscenes.py track --cfg configs/nuscenes.yaml --scenes scene-0003
```

Omit `--sequences` or `--scenes` to run the full validation split. For the full test split, run

```bash
python run_kitti.py track --cfg configs/kitti_virconv_yolo12.yaml --split test
python run_nuscenes.py track --cfg configs/nuscenes.yaml --split test
```

### Visualization with Rerun

Install [Rerun](#ii-installation) and run the matching example after tracking.
The viewer shows 3D boxes and track IDs, with point clouds when the scans are available.

```bash
python visualize.py kitti --cfg configs/kitti_virconv_yolo12.yaml --sequence 1
rerun output/kitti/0001.rrd

python visualize.py nuscenes --cfg configs/nuscenes.yaml --scene scene-0003
rerun output/nuscenes.rrd
```

## V. Training

Before training the tracker, use the dataset annotations and precomputed detections to build training samples locally.
Follow these three steps using the YAML file throughout.

### 1. Prepare annotations and detection results

Start with the detections from [Data preparation](#iii-data-preparation). Set the input paths under `prepare` in the dataset YAML.

**KITTI** · Download the tracking labels, calibration and OXTS or poses for the training split.
Place the 3D detections under `prepare.det3d` and the 2D detections under `prepare.det2`.

| Pair | 3D folder | 2D folder |
| --- | --- | --- |
| `pointgnn_rrc` | `pointgnn_eagermot` | `rrc` |
| `virconv_yolo12` | `virconv` | `yolo12` |

For PointGNN, put files in `0001/data/000000.txt` under its detector directory and retain raw logits.

**nuScenes** · Use the annotated `v1.0-trainval` metadata. Supply 3D and six-camera 2D detections for **both train and val**.
Put `train.json` and `val.json` under `prepare.det3d` and set `prepare.train_cameras` and `prepare.val_cameras` to the corresponding 2D detections.

### 2. Build training samples

`prepare` matches detections to ground-truth tracks, cuts the tracks into short sequences and saves them as `.pt` files under `cache`.

```bash
# KITTI · VirConv + YOLOv12
python run_kitti.py prepare --cfg configs/kitti_virconv_yolo12.yaml

# nuScenes
python run_nuscenes.py prepare --cfg configs/nuscenes.yaml
```

| Dataset | Example files created by `prepare` |
| --- | --- |
| KITTI · 20-frame sequences | `cache/kitti/virconv_yolo12/virconv_yolo12_train.pt` and `cache/kitti/virconv_yolo12/virconv_yolo12_dev.pt` |
| nuScenes · Car, 7-frame sequences | `cache/nuscenes/car/train_7.pt` and `cache/nuscenes/car/val_7.pt` |

nuScenes also creates 15-frame sequences for each class.

### 3. Train the tracker

`train` reads the cached samples, evaluates on the development or validation split and saves the best weights to `train.output`.

```bash
python run_kitti.py train --cfg configs/kitti_virconv_yolo12.yaml
python run_nuscenes.py train --cfg configs/nuscenes.yaml
```

For PointGNN + RRC, use `configs/kitti_pointgnn_rrc.yaml` in both KITTI commands.

The KITTI example saves `output/weights/kitti_virconv_yolo12.pt`.

For nuScenes, `train` saves a checkpoint and a JSON file of noise parameters for each class in `output/weights/nuscenes/`.
When moving the weights, copy each checkpoint and its matching JSON file (e.g., `car.pt` and `car.json`) to the same directory.

## VI. Acknowledgments

We thank the teams behind these projects for sharing their code and detections.

[EagerMOT](https://github.com/aleksandrkim61/EagerMOT) · [FusionTrack](https://github.com/zengwz/FusionTrack) · [CasTrack](https://github.com/hailanyi/3D-Multi-Object-Tracker) · [HybridTrack](https://github.com/leandro-svg/HybridTrack) · [LearnTrack](https://github.com/Still-Wang/LearnTrack) · [Fast-Poly](https://github.com/lixiaoyu2000/FastPoly)
