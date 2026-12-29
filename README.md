# AURTrack

Online 3D multi-object tracking for KITTI and nuScenes using offline camera and LiDAR detections.
Pretrained weights for KITTI Car and all seven nuScenes categories are included in
[weights](weights/). You can go straight to tracking after installation and data setup.

![KITTI tracking comparison showing a vehicle reappearing after occlusion](assets/kitti.gif)

**KITTI Tracking · sequence 0019.** Follow the vehicle in the lower-right panel.
After the occlusion, AURTrack keeps ID 171. The baseline assigns a new ID, 211.
[Watch the full 21-second comparison (MP4, 2.7 MB)](assets/kitti.mp4).

## Installation

Use Python 3.10 or 3.11 on Linux. The examples use Python 3.10 and PyTorch 2.8.
Tracking runs on CPU. Training uses CUDA when available.

Run these commands from the project directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For interactive playback, also install the Rerun viewer and SDK.

```bash
python -m pip install rerun-sdk==0.31.1
```

## KITTI

Download the [KITTI Tracking data](https://www.cvlibs.net/datasets/kitti/eval_tracking.php).
Use the left color images, calibration and OXTS. To train, also download tracking labels.
The sequence and frame numbers in the detections must match the dataset.

```text
data/KITTI/training/
  image_02/0001/000000.png
  calib/0001.txt
  oxts/0001.txt
  label_02/0001.txt
data/kitti/train/
  3d/virconv/0001/000000.txt
  2d/yolo12/0001/000000.txt
```

3D files contain KITTI camera labels with a score in column 16. Use one file per frame.
2D files contain pixel coordinates and confidence as `x1 y1 x2 y2 score`.
If you have precomputed poses, place them in `pose/0001/pose.txt` under the KITTI split root
with one 3×4 matrix per line, in frame order. Otherwise the reader uses OXTS.

### Run tracking

Pass the two detector directories directly. This example writes [KITTI-format](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) tracks to `output/kitti/0001.txt`.

```bash
python run_kitti.py track \
  --root data/KITTI/training \
  --det3 data/kitti/train/3d/virconv \
  --det2 data/kitti/train/2d/yolo12 \
  --pair virconv_yolo12 \
  --sequences 1
```

Omit `--sequences` to run all 11 validation sequences. For the testing split, use
`--pair test` and point all three paths at the testing inputs. Omit `--sequences` to run all 29 sequences.

### View the result

```bash
python visualize.py kitti \
  --tracks output/kitti/0001.txt \
  --root data/KITTI/training \
  --output output/kitti.rrd
rerun output/kitti.rrd
```

Include `velodyne/0001/000000.bin` and subsequent scans under the split root for point clouds.

## nuScenes

Download the [nuScenes metadata](https://www.nuscenes.org/nuscenes#download) and supply
offline 3D detections in nuScenes detection JSON format, including global boxes, scores and XY
velocities. Use the six-camera Cascade detections at keyframes. For example:

```text
data/nu/v1.0-trainval/scene.json
data/nu/v1.0-trainval/sample.json
data/nu/3d/val.json
data/nu/cameras/val/scene-0003.json
```

Keep all metadata tables together. Each camera file maps sample tokens to camera
sample-data tokens, then to string category IDs and lists of `[x1, y1, x2, y2, score]`.
Include all six views, with empty objects for views without detections.
See [the category mapping](nuscenes/cascade.py). The validation and test readers
also accept the original Cascade ZIP.

### Run tracking

```bash
python run_nuscenes.py track \
  --root data/nu \
  --det3 data/nu/3d/val.json \
  --det2 data/nu/cameras/val \
  --scenes scene-0003
```

This writes `output/nuscenes.json`. Omit `--scenes` for all 150 validation scenes.
For test inference use `--split test`, the test metadata and the corresponding detections.
Use the same split when recording the visualization.

### View the result

```bash
python visualize.py nuscenes \
  --tracks output/nuscenes.json \
  --root data/nu \
  --scene scene-0003 \
  --output output/nu.rrd
rerun output/nu.rrd
```

Add the corresponding `samples/LIDAR_TOP` scans under the dataset root to see the point clouds.

## Train your own weights

The following commands train the tracker using precomputed detections.
The output paths keep your new weights separate from the bundled files.

### KITTI

Use these detector subdirectories below the 3D and 2D training roots.

| Pair | 3D folder | 2D folder |
| --- | --- | --- |
| `pointgnn_rrc` | `pointgnn_eagermot` | `rrc` |
| `virconv_yolo12` | `virconv` | `yolo12` |
| `casa_rrc` | `casa` | `rrc` |
| `virconv_rrc` | `virconv` | `rrc` |

For PointGNN, put files in `0001/data/000000.txt` under its detector directory and retain raw logits.
Use the training split for all four streams. To train on just the example pair, append
`--pairs virconv_yolo12` to both commands.

```bash
python run_kitti.py prepare \
  --root data/KITTI/training \
  --det3 data/kitti/train/3d \
  --det2 data/kitti/train/2d
python run_kitti.py train --output output/weights/kitti.pt
```

Pass `--weights output/weights/kitti.pt` to the KITTI tracking command.

### nuScenes

Place `train.json` alongside `val.json` in the 3D directory and supply the training and
validation camera files in separate directories. The training command writes one checkpoint
and one JSON file per category. Keep each pair together.

```bash
python run_nuscenes.py prepare \
  --root data/nu \
  --det3 data/nu/3d \
  --train-cameras data/nu/cameras/train \
  --val-cameras data/nu/cameras/val
python run_nuscenes.py train --output output/weights/nuscenes
```

Pass `--weights output/weights/nuscenes` to the nuScenes tracking command.
