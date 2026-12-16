# Commands

Run every command from the repo folder with the venv active.

## Setup (once)

Needs Python 3.11 and git. On Windows:

```bash
git clone https://github.com/codeyson/cbp-crack-detection.git
cd cbp-crack-detection
python -m venv venv
venv/Scripts/Activate
pip install -r requirements.txt
python download_models.py
```

On macOS/Linux activate with `source venv/bin/activate`. `download_models.py` puts the weights from the GitHub Release into `models/`:
- `models/best.pt`: block detector, the default everywhere
- `models/unet_efficientnet-b0_best.pth`: crack model
- `models/height_detection.pt`: side-camera height detector
- `models/d1_msa_mobilenet.pth`, `d2_ca_efficientnet.pth`, `d3_fpn_resnet.pth`: the 3 Design Alternatives (MSA-MobileNet, CA-EfficientNet, FPN-ResNet); not released yet, train them with `evaluation/train.py --design d1|d2|d3`
- `models/d1_base_mobilenet_v3_large.pth`, `d2_base_efficientnet_b0_slim.pth`, `d3_base_resnet18_slim.pth`: their Base Models, for the Ablation (`--design d1_base|d2_base|d3_base`)
- `dataset/test/`: the frozen evaluation test set (871 crops)

Every script uses these paths by default, so `--weights` and `--ckpt` are only needed for other files.

Updating later: `git pull`, then `pip install -r requirements.txt` again if `requirements.txt` changed.

## Self-tests (no weights, no camera needed)

```bash
python block_detect.py --selftest
python crack_length.py
python infer.py --selftest
python dimensions.py --selftest
python pipeline.py --selftest
python loadcell.py --selftest
python caliper_check.py --selftest
```

Each prints `ALL PASS` (or the passing checks). Run them after any code change.

## 1.1 Block detection: `block_detect.py`

Live webcam. SPACE saves the frame and crops (only when exactly 3 blocks are found), q quits:

```bash
python block_detect.py --cam 0 --conf 0.3 --out captures
```

One photo:

```bash
python block_detect.py --img rig.jpg --out blocks_out
```

Score against a Roboflow YOLOv8 export (pass = all blocks found with IoU >= 0.8):

```bash
python block_detect.py --yolo_dir "CBP Block Detection.v3i.yolov8"
```

Options: `--conf` (YOLO confidence, default 0.5), `--erode_px` (interior shrink, default 6), `--edge_frac` (interior shrink per side as a fraction of the box, default 0.10; keeps side walls and shadows out of the crack measurement).
Output per photo: `*_overlay.png`, `*_<Left|Middle|Right>_crop.png`, `*_summary.json` (+ `*_raw.png` in webcam mode).

## 1.2 Dimensions: `dimensions.py`

### One-time setup

Make an ArUco marker, print it, and measure the black square side with calipers (in mm):

```bash
python dimensions.py --make_marker marker.png
```

Camera calibration: take about 15 photos of a printed checkerboard at different angles, put them in one folder. `--board` is the number of INNER corners (cols x rows), `--square_mm` the measured square size:

```bash
python dimensions.py --calibrate_camera checker_photos/ --board 9x6 --square_mm 25 --calib calib.json
```

Store the rig scale (marker lying on the bed, camera in its final position). Writes `mm_per_px_bed` (and `cam_height_mm` if the camera is calibrated) into `calib.json`, so later runs need no marker:

```bash
python dimensions.py --img marker_on_bed.jpg --scale_ref 50 --save_calib --calib calib.json
```

Side-camera height. Mount the second camera level with the blocks, lens at about half the block
height (above the tops it sees a strip of the top face), facing the long side of the row so all 3 blocks stand side
by side, plain backdrop behind. Needs `models/height_detection.pt`.

Quick calibration, one block: measure the Middle block's height with calipers, take a side photo (`side.png` in
`pipeline_out/<time>/` after a SPACE in `pipeline_ui.py`), then (replace 60.2 with your caliper reading):

```bash
python dimensions.py --side_img side.png --known_mm 60.2 --block Middle --calib calib.json --conf 0.3
```

It saves `side_coef` and prints all 3 heights in mm. Until then H shows `-`.

Better calibration, several heights: photograph blocks measured by calipers on the rig, print each block's
`side_px`, and write a CSV with rows `side_px,height_mm`:

```bash
python dimensions.py --side_img side.jpg --conf 0.3
```

```bash
python dimensions.py --fit_side side_samples.csv --calib calib.json
```

Use at least 6 blocks of different heights (or the same blocks raised on shims of known thickness). If the side
camera looks at the row from the back, so its left is the top camera's right, add `"side_flip": true` to `calib.json`.
Redo the fit whenever the side camera moves.

Side-camera lens calibration (do it before the fit above, so the fit uses undistorted px): about 15 checkerboard
photos taken with the side camera:

```bash
python dimensions.py --calibrate_camera side_checker/ --camera side --board 9x6 --square_mm 25 --calib calib.json
```

Side ArUco (catches a bumped side camera): print `marker.png` small enough to fit beside the row, glue it on a
stiff card standing in the blocks' front-face plane (against the stop, never hidden by a block), measure its black
square, and add `"side_marker_mm": <mm>` to `calib.json`. H then comes from the marker (`H_source` side_marker),
the fit is kept as `H_fit_mm`, and a gap above 1 mm warns that the camera moved.

### Measuring

Top + side photo using `calib.json` (H from the side camera, also used to correct L/W):

```bash
python dimensions.py --img top.jpg --side_img side.jpg --calib calib.json
```

Live webcams: use `pipeline_ui.py` (below).

Pass/fail against the standard: put the blocks' nominal size in `calib.json` once, `"nominal_mm": [L, W, H]`.
Tolerance defaults to ASTM C936 (1.6, 1.6, 3.2 mm); override with `"tol_mm"` or `--nominal` / `--tol`:

```bash
python dimensions.py --img photo.jpg --calib calib.json --nominal 200,100,60 --tol 1.6,1.6,3.2
```

A block out of tolerance (L/W/H or weight) is graded Type C by the pipeline.

### Accuracy against calipers (objective 2)

Capture the test blocks with `pipeline_ui.py`, then write the caliper sheet, fill 3 readings per dimension, compare:

```bash
python caliper_check.py --template caliper.csv
python caliper_check.py caliper.csv
```

Writes `evaluation/results/dimension_accuracy.csv`: bias, MAE, max error per dimension and Left/Middle/Right,
against L/W 0.5 mm and H 1.0 mm.

Options: `--conf`, `--out` (default `dims_out`).
Output: `*_dims.png` (outline, L/W/H, pass/fail) and `*_dims.json`. `bad_outline` = outline not rectangular enough, numbers not trusted.

## 1.2 Weight: load cells (`firmware/loadcells/`, `loadcell.py`)

One load cell per block position (Left, Middle, Right), 3x HX711, ESP32-S3, USB cable to the PC.
Firmware: `firmware/loadcells/hx711_monitor.ino`. Pins (DT / SCK): Left 5 / 4, Middle 7 / 6, Right 16 / 15.
It streams `DATA,<left_kg>,<middle_kg>,<right_kg>` every 250 ms (`NA` = that HX711 gives no reading).

Flash the ESP32-S3 (once):

1. Arduino IDE: install the "esp32" boards (Espressif) and the library "HX711" by Bogdan Necula.
2. Open `firmware/loadcells/hx711_monitor.ino`, board "ESP32S3 Dev Module". Tools -> USB CDC On Boot must match the USB-C port the PC uses: **Disabled** for the "COM"/UART port (CH343, shows as "USB-Enhanced-SERIAL CH343"), **Enabled** for the native "USB" port. Wrong setting: the port opens but no `DATA` lines arrive ("does not stream like the ESP32").
3. Upload. Close the Serial Monitor before running the Python commands (only one program can hold the port).

Find the port: Device Manager -> Ports (COM5 etc.) on Windows, `/dev/ttyACM0` on Linux.

Tare and calibration are the `OFFSETS` and `CALIBRATION_FACTORS` constants in the sketch (already calibrated).
Redo them and re-upload if a cell or platform is moved. Check the weights:

```bash
python loadcell.py --port COM5
```

It prints the 3 weights in grams: check them against a kitchen scale.

## 1.3 Crack segmentation: `infer.py`

Run on a block crop (e.g. from `block_detect.py`):

```bash
python infer.py --img captures/<stamp>_Left_crop.png --out results --threads 4
```

Crack length in mm: use the pipeline (below).
Options: `--tile 256`, `--overlap 64`, `--batch 8`, `--thresh 0.5`.

Note: the model is DeepCrack-pretrained only. It is not reliable on pavers until fine-tuned.

## End-to-end pipeline: `pipeline_ui.py` / `pipeline.py` (start here)

Detect + crop, dimensions, weight, crack mask, crack length and grade for all 3 blocks in one go.
Grade: **Reject** when the L/W/H or weight tolerance check fails, otherwise the classifier's Type A/B/C on the whole block crop (grayscale). `crack_type` and `crack_ratio` in `summary.json` give the Type by the 1/3 rule from the measured longest crack (A no crack, B ≤ 1/3 of the block side it runs along, C longer), to check the classifier against.
The classifier is D1 (MSA-MobileNet, `models/d1_msa_mobilenet.pth`); `--design d2|d3|d1_base|d2_base|d3_base` swaps it, `--design none` skips grading.

Live, one window (both cameras on top, results table below). SPACE / Capture grabs top + side + load cells,
R back to live, Q quits:

```bash
python pipeline_ui.py --cam 0 --side_cam 1 --calib calib.json --scale COM5 --nominal 200,100,60 --tol 1.6,1.6,3.2 --nominal_g 2400 --tol_g 100
```

(`--nominal_g`/`--tol_g` above are example numbers: use the values from the standard.)
Leave out `--scale` to run without load cells. If the second camera does not open, plug it into a different USB port
(two 2K cameras can overload one port). `--img top.png --side_img side.png` instead of `--cam`/`--side_cam` tries the
window without the rig.

At startup it prints a `setup:` block saying what it can measure. Below the table, lines say why a value is missing:
- H shows `-`: the side camera is not calibrated yet. Run `dimensions.py --known_mm` (see 1.2); H is then in mm.
- Weight `-`: the load-cell read failed at capture (reason shown, e.g. one HX711 gave no reading). A failed read
  falls back to the live reading when that is under 2 s old. Check the cells with `python loadcell.py --port COM5`.

Offline on saved photos, no window (same code as live, no load cells):

```bash
python pipeline.py --img top.png --side_img side.png --calib calib.json
```

Scale: `--scale_ref 50` (ArUco in frame) or `mm_per_px_bed` in `--calib`. With neither, dimensions are skipped and crack length is in px.
Also takes `--conf` (default 0.3 here), `--edge_frac` (default 0.10), `--weights`, `--ckpt`, `--side_weights`, `--nominal`, `--tol`, `--thresh`, `--threads`, `--backbone`, `--design`.
Output: `pipeline_out/<timestamp>/` with `off.png`, `side.png`, `side_overlay.png`, `overlay.png` (with weight), `table.png` (the results window), `<Label>_crop.png`, `<Label>_mask.png`, `summary.json` (values incl. `weight_g`, `grade`, `class_grade`, warnings, per-step timings, model names). Every capture also adds one row per block to `pipeline_out/results.csv` (L, W, H, side px, weight, result, crack, grade), so all captures open in one spreadsheet. Nothing is saved unless exactly 3 blocks are found.

## Training (Google Colab, not on this PC)

- `crack_pretrain_unet.ipynb`: crack U-Net. Set `BACKBONE`, re-run the model cell before every training run.
- `train_block_yolov8.ipynb`: YOLOv8 block detector on a T4.
