# CBP Crack Detection

Software that checks concrete paving blocks for quality using two cameras and load cells, and sorts each block into Grade A, B or C.

## Why this project exists

Concrete block pavers (CBPs) are usually checked by hand: someone measures them, weighs them and looks for cracks. That is slow and depends on who is checking. Some tests also destroy the block.

This project is the software side of a thesis:

> *Design of a Deep Learning-Based Quality Classification System for Non-Destructive Concrete Block Pavement Grading with Optimized Formula Mixture Recommendation*

The goal is a rig that grades blocks quickly and the same way every time, without damaging them.

## How it works

Three blocks are placed on the rig at a time. Then:

1. **Take a photo.** A camera above the rig takes one picture of all three blocks.
2. **Find the blocks.** A trained detector (YOLOv8) checks that there are exactly three blocks and labels them Left, Middle and Right. If it does not see three, it asks the user to re-place them.
3. **Cut out each block.** Each block is cropped into its own image. The edges are trimmed so they are not mistaken for cracks.
4. **Measure size and weight.** Length and width come from the photo, using a printed marker or a saved calibration to turn pixels into millimetres. Height comes from a second camera that looks at the blocks from the side. Weight comes from one load cell under each block.
5. **Find cracks.** A crack model (U-Net) marks every crack pixel on each block. The software then measures the total crack length in millimetres.
6. **Grade the block.**
   - If the size or weight is outside the allowed tolerance, the block is **rejected**.
   - Otherwise, an image classifier (D1, MSA-MobileNet) looks at the block crop and decides **Grade A, B or C**.
     Chipped, spalled or shattered blocks are **Grade C**. The crack length is reported next to it.

## Current status

| Part | Status |
|---|---|
| Finding the 3 blocks and cropping them | Working |
| Measuring length, width and height | Working, needs calibration on the real rig |
| Crack detection and crack length | Working, but **not yet reliable on pavers** (see below) |
| Weight from load cells | Built (ESP32-S3 firmware + `loadcell.py`), calibrated in the sketch |
| Grading (A/B/C/Reject) | Working: Reject from the tolerance checks, A/B/C from the D1 classifier |
| One-button run of the whole process (`pipeline_ui.py`) | Working, up to the grade |
| Mix formula recommendation | Out of scope for this repo |

## Important things to know

- **The crack model is not trained on pavers yet.** It was trained on a public crack dataset (DeepCrack). It must be fine-tuned on photos from this rig before its results can be trusted.
- **Calibrate whenever the setup changes.** If a camera moves, redo the calibration, or the measurements will be wrong.
- **Use one camera.** Training and real use should use the same camera and lighting. Mixing cameras makes the model less accurate.
- **The grade thresholds must be set before the main data collection.** Changing them afterward means re-checking everything.
- **Model files are not in git.** `python download_models.py` fetches them from the GitHub Release into `models/`.
- **Only rectangular blocks are supported.**

## What is in this folder

| File | What it does |
|---|---|
| `pipeline_ui.py` | Live window: both cameras + load cells, one capture -> size, weight, cracks, grade. Start here |
| `pipeline.py` | The measuring code behind it; also runs offline on saved photos |
| `download_models.py` | Downloads the trained models into `models/` |
| `block_detect.py` | Finds the 3 blocks and crops them |
| `dimensions.py` | Measures length, width and height; calibration tools |
| `infer.py` | Runs the crack model on a block image |
| `crack_length.py` | Turns a crack mask into a length |
| `loadcell.py` | Reads the 3 block weights streamed by the ESP32-S3 |
| `firmware/loadcells/` | ESP32-S3 sketch for the 3 load cells (HX711), calibration constants inside |
| `train_block_yolov8.ipynb` | Trains the block detector (Google Colab) |
| `crack_pretrain_unet.ipynb` | Trains the crack model (Google Colab) |
| `evaluation/` | Compares 3 classifier designs against the thesis design constraints. Guide: [evaluation/README.md](evaluation/README.md) |
| `marker.png` | ArUco marker to print for the mm scale |
| `COMMANDS.md` | Setup steps and every command to run |

## Getting started

Needs Python 3.11 and git. On Windows:

```bash
git clone https://github.com/codeyson/cbp-crack-detection.git
cd cbp-crack-detection
python -m venv venv
venv\Scriptsctivate
pip install -r requirements.txt
python download_models.py
python pipeline_ui.py --cam 0 --side_cam 1
```

A window shows both cameras with a box around each block. Press SPACE to run the whole check, Q to quit. Results are saved in `pipeline_out/`.

- No camera at hand: `python pipeline.py --img top.png --side_img side.png`
- Wrong camera: swap the `--cam` / `--side_cam` numbers
- Lengths in mm need a scale: print `marker.png`, measure its black square with calipers, place it beside the blocks at block-top height, add `--scale_ref <mm>`. Details in "1.2 Dimensions" in [COMMANDS.md](COMMANDS.md).
- Already cloned: `git pull`, then `pip install -r requirements.txt` if it changed.

Check the install without a camera:

```bash
python pipeline.py --selftest
```

It should end with `ALL PASS`. All commands and calibration steps are in [COMMANDS.md](COMMANDS.md).

## Credits

The crack model was pretrained on DeepCrack (Liu et al., 2019, CC BY 4.0).

## License

MIT. See [LICENSE](LICENSE).
