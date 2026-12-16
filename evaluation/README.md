# Design Constraint Evaluation

This folder compares 3 alternative designs of the grading classifier against the thesis design constraints. The rest of the repo (block detection, dimensions, U-Net) is not touched.

Each design is a deep-learning image classifier. It takes one block crop and outputs grade **A, B or C**. Reject is decided separately by the dimension and weight checks, which are the same for every design and are not part of this comparison.

| Design | Model | Size | Architecture family | Built for |
|---|---|---|---|---|
| D1 | **MSA-MobileNet** (Proposed Design) | 4.26M params, 224 px | MobileNetV3-Large + Crack Spatial Attention + Multi-Scale Fusion Head | Thin cracks and crack extent (the 1/3 rule) at MobileNet speed |
| D2 | EfficientNet-B0, slim | 2.9M params, 160 px | Compound-scaled MBConv; stage 7 and the 1280-channel head removed | Speed and memory |
| D3 | ResNet18, slim | 2.8M params, 224 px | Residual blocks; last stage (layer4) removed | Speed and memory |

Params are with the 3-class head. D2 and D3 were slimmed to compete with D1 on inference time and memory. Each design's input size is the largest that keeps it about as fast as D1 on the rig CPU (untrained, real crops): D1 23.2 ms, D2 24.5 ms, D3 22.8 ms. The full D2/D3 at 192 px were also tried: slower (29.5 / 25.0 ms) and not consistently more accurate. See `designs.py`.

All three start from ImageNet weights and are fine-tuned on our crops (transfer learning). The code is in [designs.py](designs.py).

## D1, the Proposed Design: MSA-MobileNet

D1 is our own design ([ADR 0001](../docs/adr/0001-proposed-design-msa-mobilenet.md), terms in [CONTEXT.md](../CONTEXT.md)). The 1/3 crack rule needs two things: fine detail, to see whether a thin crack exists, and global extent, to see how long it is against the block. Plain MobileNetV3 classifies only from its last 7x7 feature map, where thin cracks are mostly gone. Most of its test errors were Type C predicted as B: 14 of 81 C crops. MSA-MobileNet splits MobileNetV3-Large at the 28x28 x 40-channel stage (`features[:7]`) and adds two parts:

- **Crack Spatial Attention.** A 7x7 conv over the channel mean and max scores every location of the 28x28 map, and the map is multiplied by `2·sigmoid(score)` before it goes deeper. This is the CBAM spatial branch. It lets crack pixels through and damps surface texture and dust.
- **Multi-Scale Fusion Head.** The classifier reads `[late 960-ch average, early 40-ch max]` instead of the late features only. It uses max rather than mean because a thin crack covers few pixels and a mean would dilute it.

Both parts are zero-initialised, so at epoch 0 MSA-MobileNet gives exactly the pretrained MobileNetV3's output (checked by `ablation.py --selftest`). They add 0.05M parameters and no measurable CPU time.

### Ablation and Acceptance Gate

`ablation.py` trains 4 models with 3 seeds (0, 1, 2) through both stages, CICS then rig fine-tune: A0 plain MobileNetV3 (Base Model), A1 attention only, A2 fusion only, and D1 with both. It reports mean ± SD for misclassification, Type C recall and inference time. D1 is kept only if, on the CICS test set, its mean misclassification is no worse than A0 and its inference time is at most 1.2 × A0. If it fails, up to 3 Variants are tried (`designs.TAP`), picked on validation accuracy, never test, and all are reported. Ablation results stay in `results/ablation/` and never enter the trade-off.

```bash
python evaluation/ablation.py train --cics dataset --rig rig_split      # Colab GPU (train_designs.ipynb)
python evaluation/ablation.py evaluate --cics dataset --rig rig_split   # rig laptop: inference time on the rig CPU
python evaluation/ablation.py summary                                   # results/ablation/summary.csv + gate verdict
```

Why these three:
1. **Same weight class.** All are lightweight, 5–12M parameters, and all ran within about 1.5× of each other on real crops. A heavy model such as ResNet50 (25.6M, about 4× slower) was left out, because it would lose speed and memory by default.
2. **Different architecture families.** Each one was designed with a different goal, so each has a likely strength.
3. **One framework.** All three come from torchvision and use the same training and prediction code. Only the architecture changes, so the framework cannot cause a difference.
4. **Practical.** All are common in concrete-crack classification studies, have ImageNet weights, and run on a CPU MiniPC.

## How each constraint is measured

| Constraint | Metric | How | Winner | Script |
|---|---|---|---|---|
| Reliability | Misclassification rate (%) | `(1 - accuracy_score) x 100` on the test set | lowest | `evaluate.py` |
| Performance | Average inference time (s) | `time.perf_counter()` around every prediction | lowest | `evaluate.py` |
| Efficiency | Average memory usage (%) | `psutil` `memory_percent()` after every prediction, averaged over 20 runs | lowest | `evaluate.py` |
| Manufacturability | Training time (s) | `time.perf_counter()` before and after training | lowest | `train.py` |
| Sustainability | Maintainability Index | `radon` on the design's source code: `designs.py` plus the part of its torchvision architecture file it uses, weighted by lines of code | highest | `evaluate.py` |

Rules that keep it fair:
- Same dataset split, epochs, batch size, and seed for every design. Input size is per design (`designs.IMGSZ`: D1 224, D2 160, D3 224 px).
- Training runs in Colab on the same GPU type. The GPU name is saved with the result.
- Downloading the ImageNet weights is not counted in training time.
- Final inference runs on the MiniPC (the rig computer), one design per run, with other apps closed. The first 5 predictions (warm-up) and reading the image from disk are not timed.
- Radon measures the code a future researcher would read to change a design: our `designs.py` (the same for all three) plus the used part of that model's torchvision file (`mobilenetv3.py`, `efficientnet.py` or `resnet.py`). Used = every top-level class or function with a line that runs while the model is built and predicts once, plus the imports (`designs.source_code`).

Outputs go to `evaluation/results/`:
- `training_time.csv`
- `evaluation.csv`
- `confusion_<design>.csv`

Each `evaluate.py --design dX` call does **20 runs**, each in a fresh process with one inspection cycle over all the images. The 20 rows share one batch ID. `tradeoff.py` averages the newest batch of each design and ignores older batches. A run takes about 20 s on 36 crops, so one design takes about 7 minutes. Use `--runs 1` for a quick check.

## What can be done without the A/B/C dataset

| Constraint | Without dataset? |
|---|---|
| Sustainability (MI) | Yes, final. Radon only reads code |
| Performance, Efficiency | Yes, provisional. Speed and memory depend on the model's size, not on what it learned. Re-run on the trained models for the final table |
| Manufacturability | Rehearsal only. Training time depends on dataset size |
| Reliability | No. Needs verified A/B/C labels |

## Step by step

Run all commands from the repo folder, with the venv active.

### Part A: Now (no dataset needed)

1. Install the extras:

   ```bash
   pip install -r requirements.txt -r evaluation/requirements.txt
   ```

2. Check that everything works. This creates fake images, trains each design for 1 epoch, and evaluates it. It takes a few minutes and must end with `selftest: ALL PASS`. The numbers it prints mean nothing.

   ```bash
   python evaluation/evaluate.py --selftest
   ```

3. The Maintainability Index needs no separate step: every `evaluate.py` run records it in `maintainability_index`, and it is already the final value.

4. Get provisional inference time and memory. These use real block crops at 224 px with untrained models; speed and memory depend on the model's size, not on what it learned.
   - Put real crops in a folder named `crops`: copy only the `*_crop.png` files from `captures`, because that folder also holds raw frames and overlays.
   - Run once per design:

   ```bash
   python evaluation/evaluate.py --design d1 --img_dir crops
   ```

   Repeat with `--design d2` and `--design d3`.

   These rows go to `evaluation/results/provisional/`, never into the final table. Every row records the `device` (computer name) it ran on. View the table and the trade-off analysis:

   ```bash
   python evaluation/tradeoff.py --results evaluation/results/provisional
   ```

   Numbers from the dev laptop are only a preview. The final ones come from the MiniPC in step 11.

### Part B: Build the dataset

Types follow the revised criteria: **A** no visible crack, **B** longest crack ≤ 1/3 of the block dimension it runs along, **C** longer (`crack_length.crack_type`). Training has two stages, both 3-class:

- **Stage 1, pre-train on CICS** (public, 330 px grayscale tiles; the tile stands in for the block, so labels are a proxy).
- **Stage 2, fine-tune and test on rig crops of whole blocks**, labelled by the rule. The test result for the paper comes from stage 2.

5. Get the A/B/C criteria validated by the expert and adviser. **Do this before labeling.** Changing them later means relabeling everything.
6. Stage 1 data. Split CICS by photo (rotated, flipped, resized and re-saved copies are grouped by perceptual hash and stay in one split; val and test keep one image per photo), then relabel B/C by the measured longest crack. Each command ends with a leak check that must say `leaks: 0 ... 0`:

   ```bash
   python evaluation/make_split.py raw dataset_clean
   python evaluation/relabel.py dataset_clean dataset_rule
   python evaluation/make_split.py --check dataset_rule
   ```

   `dataset_rule/labels.csv` lists every photo with its measured ratio. CICS cracked photos where the U-Net finds no crack are left out; CICS no-crack photos where it finds one stay A and are marked `check`.
7. Stage 2 data. Capture blocks on the rig, each block once per pose. Aim for **at least 100 blocks per Type**, under the final camera and lighting:

   ```bash
   python block_detect.py --cam 0 --conf 0.3 --out captures
   python evaluation/relabel.py --suggest captures raw_rig
   ```

   `--suggest` sorts the `*_crop.png` files into `raw_rig/A|B|C` by the rule. **Check every crop by eye** and move wrong ones; two people when possible. Then split: `python evaluation/make_split.py raw_rig rig_split`.

   From now on, **never use any `test` folder for anything except step 11.**

### Part C: Final evaluation

8. Stage 2 fine-tune (after step 9), per design, from its stage 1 weights. Rig sets are small, so the laptop CPU is enough:

   ```bash
   python evaluation/train.py --design d1 --data rig_split --init models/d1_msa_mobilenet.pth --out models_rig --lr 1e-4
   ```

   Repeat for `d2` (`models/d2_efficientnet_b0.pth`) and `d3` (`models/d3_resnet18.pth`). Fine-tune time goes to `results/finetune/training_time.csv`. Evaluate on the rig test set in step 11 with `--data rig_split --weights models_rig/<file>.pth`.
9. Stage 1 train in Colab:
   - Zip `dataset_rule` as `dataset/...` (the notebook expects that folder name) and upload `dataset.zip` to Google Drive at `MyDrive/cbp/dataset.zip`. One zip uploads much faster than thousands of files:

     ```bash
     python -c "import os, zipfile; z = zipfile.ZipFile('dataset.zip', 'w'); [z.write(os.path.join(d, f), os.path.join('dataset', os.path.relpath(os.path.join(d, f), 'dataset_rule'))) for d, _, fs in os.walk('dataset_rule') for f in fs]; z.close()"
     ```
   - Open `evaluation/train_designs.ipynb` in Colab and pick the T4 GPU.
   - Run all cells. It trains D1, D2 and D3 with the same settings.
   - It downloads `designs_out.zip`, which holds the weights and `training_time.csv`. This is the **final** training time.
10. Set up the MiniPC, the computer that runs the rig. Do this once:
    - Install Python 3.11 and git.
    - Clone the repo, create the venv, and install everything (same steps as the root README):

    ```bash
    pip install -r requirements.txt -r evaluation/requirements.txt
    ```

    - Run `python download_models.py`. It fetches the 3 design weights into `models/` and the test split into `dataset/test` (GitHub Release `designs-v1`). `evaluation/results/training_time.csv` is in git.
    - After a new training run instead: unzip `designs_out.zip` in the repo folder, copy `dataset/test` over, commit the new `training_time.csv`, and upload the 3 `.pth` files and `dataset_test.zip` (`python -c "import shutil; shutil.make_archive('dataset_test', 'zip', '.', 'dataset/test')"`) to a new Release, then change `designs-v1` in `download_models.py`.
11. On the MiniPC, plug in the power, close other apps, and run each design. These are the **final** misclassification, inference time and memory values:

    ```bash
    python evaluation/evaluate.py --design d1
    ```

    Repeat with `--design d2` and `--design d3`. Run step 12 on the MiniPC, or copy `evaluation/results/` back to the laptop first.
12. Run the trade-off analysis for Chapter 4. It prints the table with the winner per constraint and saves the charts. Run it again whenever the results or `constraints.json` change:

    ```bash
    python evaluation/tradeoff.py
    ```

    It also works in Part A. Any constraint that doesn't have a value for every design yet is skipped.

## Trade-off analysis (`tradeoff.py`)

The constraints live in [constraints.json](constraints.json), not in code. Each one has:
- a name
- the metric
- the results CSV and column it comes from
- whether `lower` or `higher` is better
- a weight

Add, remove or reweight constraints there. Weights are relative: `1,1,1,1,1` and `0.2` each give the same result.

| Step | Formula | Output |
|---|---|---|
| Normalized score (0–10) | lower is better: `best / value x 10`; higher is better: `value / best x 10` | `radar.png`, `tradeoff.csv` |
| Overall score | `sum(weight x score)`, with the weights scaled to sum to 1 | `tradeoff.csv`, rows in rank order |
| Pareto | a design is optimal unless another design is at least as good on every constraint and better on one | `pareto_optimal` column |
| Sensitivity | each constraint's weight is swept from 0 to 1, and the others keep their ratios | `sensitivity.png`, printed flip weights |
| Run consistency | one polar chart per constraint that varies between runs: each angle is one run, the radius is that run's value | `runs.png` |

How to read the output:
- **All designs are Pareto-optimal** means each one wins somewhere. None is simply worse, so the fight is close.
- **A small overall margin** also means the fight is close.
- **In `sensitivity.png`**, a red line marks the weight where the winner changes.
  - A red line close to the gray line (the current weight) means the winner is fragile.
  - "winner never changes" means the winner holds no matter how important that constraint is.
- **In `runs.png`**, lines that stay apart all the way around mean the ranking holds in every run. Lines that cross mean the designs are too close to separate on that constraint.
  - Only inference time and memory change from run to run.
  - The Maintainability Index, misclassification (with fixed trained weights) and training time are the same every run, so they are not drawn.

## Notes for the paper

- Each torchvision architecture file holds the whole model family. For example, `resnet.py` has ResNet18 through ResNet152, and `efficientnet.py` has B0–B7 and V2. The Maintainability Index counts only the classes and functions the design runs, so the other family members do not count against it. Shared config functions (`_mobilenet_v3_conf`, `_efficientnet_conf`) are kept whole, including their branches for the other variants. Say this when you report the Maintainability Index.
- All three designs use identical augmentation (random resized crop and flips), optimizer (Adam, lr 0.001), epochs, image size and batch size.
- `confusion_<design>.csv` shows which grades get mixed up. Panels usually ask for it.
- Report the hardware with the results:
  - the CPU and total RAM (saved in `evaluation.csv`)
  - the GPU (saved in `training_time.csv`)
