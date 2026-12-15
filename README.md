# EmoZone-Talker: Regional Semantic Control of Audio-Driven 3DGS Talking Heads via Facial Action Units

<div align="center">
  <img src="media/teaser.png" alt="Fine-grained AU control and temporal editing results">
  <br>
  [Paper](https://doi.org/10.1145/3767308.3835650) / [Pretrained Models](#released-example-mead_long_new-iteration-10000) / [Training](#training) / [Inference](#render-the-held-out-sequence)
</div>

This repository provides the EmoZone-Talker training and inference code. The model combines audio with editable facial Action Unit (AU) trajectories to control local expressions in audio-driven 3D Gaussian talking heads.

![Method overview](media/method.png)

![Silent animation of the EmoZone-Talker supplementary demo](media/supplementary-video.webp)

[Download the original supplementary MP4 with audio](https://github.com/HMQH/Emozone-Talker/raw/refs/heads/main/media/EmoZone-Talker_Supplementary_Video_20261026_22352127.mp4)

The implementation includes two research components:

- **SZ-PAB** (Synergy Zones with Prioritized Attention Bias) adds learnable region-conditioned audio/AU biases before attention softmax and a regional attention alignment loss.
- **CIT-AE** (Channel-Independent Temporal AU Encoder) applies independent temporal convolutions to AU1/AU2/AU4/AU6/AU9, extracts center-frame responses, and encodes them with a shared AU encoder.

The editable AU controls are AU1, AU2, AU4, AU6, and AU9. AU45 controls blinking.

## License

This code retains the non-commercial research and evaluation terms in [LICENSE.md](LICENSE.md). It builds on [GaussianTalker](https://github.com/joungbinlee/GaussianTalker) and 3D Gaussian Splatting; bundled dependencies retain their own licenses.

## Setup

Run commands from the repository root. The reference environment is Python 3.8, PyTorch 1.13.1, and CUDA 11.7. Compile the bundled CUDA extensions on your machine and install FFmpeg on `PATH`.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone --branch cit-ae-sz-pab-update https://github.com/HMQH/Emozone-Talker.git
cd Emozone-Talker
git config --local lfs.url https://github.com/HMQH/Emozone-Talker.git/info/lfs
git lfs pull
conda create -n emozone python=3.8 -y
conda activate emozone
pip install -r requirements.txt
pip install -e submodules/custom-bg-depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn
export EMOZONE_ROOT="$PWD"
```

The MEAD_long_new binary weights are stored in Git LFS. Install Git LFS before cloning, and run `git lfs pull` if your checkout contains small pointer files instead of the tensors. Reduce `--batch 32` if GPU memory is insufficient. CSV-driven inference does not require JAANet or its checkpoints. Training with the configured AU teacher loss requires them separately.

## Released example: MEAD_long_new, iteration 10,000

[Browse/download the released model](weights/MEAD_long_new). This model was copied from the experiment `loss_same_att_constraint_sz_pab_and_cit_ae_retrain/MEAD_long_new`, at iteration 10,000. It enables **both SZ-PAB and CIT-AE** (`main_scalar`, `shared`, window 8, hidden 128, shared dimension 64). CIT-AE uses offsets `[-4,-3,-2,-1,0,1,2,3]` and repeats boundary frames. It uses future context and is intended for offline inference.

The release contains the final inference snapshot and the full iteration-10,000 training checkpoint, about 72 MiB in total. Intermediate iterations, training logs, and rendered images are excluded.

```text
weights/MEAD_long_new/
  cfg_args                          # saved arguments with portable paths
  chkpnt10000.pth                    # full checkpoint; not render.py's input
  SHA256SUMS
  point_cloud/iteration_10000/
    point_cloud.ply
    deformation.pth                 # includes trained CIT-AE and SZ-PAB parameters
    deformation_table.pth
    deformation_accum.pth
    sz_regions.pt                   # fixed canonical region definitions
    au_temporal_config.json
```

`render.py` reads the `point_cloud/iteration_10000/` files. Keep them together; do not substitute an older checkpoint or render this model with the legacy configuration. Verify the downloaded files with:

```bash
(cd weights/MEAD_long_new && sha256sum -c SHA256SUMS)
```

The earlier [11-subject weights archive](https://github.com/HMQH/Emozone-Talker/releases/download/weights-v1/emozone-talker-weights-iter10000.zip) is a separate release. Use the configuration appropriate to each checkpoint.

### Example subject data

`MEAD_long_new` is the local name of the processed subject sequence used by this checkpoint, not an official MEAD split name. The existing example has 6,060 source/AU frames: training IDs 0–5,508 (5,509 frames) and validation IDs 5,509–6,059 (551 frames). The supplied source manifest describes one range, 0–6,059. Preserve the original frame ordering, cameras, and split when using this model; arbitrary MEAD clips cannot replace this trained subject.

The model weights are included, but the processed subject images, audio, and tracking assets are **not** included. Obtain the matching data separately. For preparing new subjects, follow [GaussianTalker data preparation](https://github.com/joungbinlee/GaussianTalker#data-preparation) and obtain MEAD from its original distribution. The preprocessing pipeline and third-party preprocessing models are not bundled here. Without the matching processed subject data, this release is not a standalone text/audio-to-video demo.

Expected layout:

```text
data/MEAD_long_new/
  gt_imgs/
  ori_imgs/                         # numbered RGB frames and matching .lms landmarks
  torso_imgs/
  parsing/
  au.csv
  aud_ds.npy                        # source DeepSpeech features
  aud.wav
  aud_train.wav
  aud_novel.wav
  bc.jpg
  track_params.pt
  transforms_train.json
  transforms_val.json
  clip_boundaries.json
```

A portable copy of the example's [clip manifest](examples/MEAD_long_new/clip_boundaries.json) is included. Copy it only when the processed AU bank and frame order match the example exactly:

```bash
cp examples/MEAD_long_new/clip_boundaries.json data/MEAD_long_new/clip_boundaries.json
```

A manifest has `total_frames` and a `clips` list with inclusive `start_frame`/`end_frame` values. Clip ranges must cover every AU row without gaps or overlaps. For a different sequence, provide its real clip boundaries. Train and validation windows are built separately.

### Render the held-out sequence

```bash
python render.py \
  -s "$EMOZONE_ROOT/data/MEAD_long_new" \
  --model_path "$EMOZONE_ROOT/weights/MEAD_long_new" \
  --configs arguments/cit_ae_64_dim_1_render.py \
  --iteration 10000 \
  --batch 32 \
  --skip_train
```

This renders the validation split (551 frames for the example). Outputs are written to `weights/MEAD_long_new/test/ours_10000/`, including the rendered video and diagnostic attention videos. `--skip_train --skip_test` is intended for custom driving and produces no split video without `--custom_aud`.

### Drive with custom audio and AU values

Prepare a WAV, its aligned DeepSpeech feature array of shape `[N,16,29]`, and an AU CSV. Use the same frame rate as preprocessing (the renderer exports 25 FPS). CSV columns are `AU01_r`, `AU02_r`, `AU04_r`, `AU06_r`, `AU09_r`, and `AU45_r`. The five expression controls support OpenFace `[0,5]` or normalized `[0,1]` input. Supply OpenFace `[0,5]` units for AU45 blinking. Keep AU values, audio features, and rendered frames aligned.

With the files under `data/may/`, use absolute paths because the loader otherwise resolves custom paths relative to the subject directory:

```bash
python render.py \
  -s "$EMOZONE_ROOT/data/MEAD_long_new" \
  --model_path "$EMOZONE_ROOT/weights/MEAD_long_new" \
  --configs arguments/cit_ae_64_dim_1_render.py \
  --iteration 10000 \
  --batch 32 \
  --custom_aud "$EMOZONE_ROOT/data/may/aud.npy" \
  --custom_wav "$EMOZONE_ROOT/data/may/aud.wav" \
  --custom_au "$EMOZONE_ROOT/data/may/au.csv" \
  --skip_train --skip_test
```

**Current duration limit:** the custom path uses `transforms_val.json` as its camera sequence. For this example it renders 551 frames (22.04 seconds at 25 FPS). A longer custom AU CSV is truncated to the first 551 rows; a shorter CSV is rejected by CIT-AE. It does not automatically render all 6,073 rows of a longer CSV or loop the camera path. Prepare the custom inputs for the 551-frame interval. Outputs are under `weights/MEAD_long_new/custom/ours_10000/`.

The render configuration explicitly sets `au_allow_single_clip=True` for a continuous custom trajectory. For concatenated clips, set `custom_au_clip_manifest` in that configuration to a manifest covering the **551 retained AU rows**. The source data uses its own `au_clip_manifest`. Configuration values are merged after command-line parsing, so a configuration can overwrite a CLI flag. Check the printed Namespace to confirm the effective values.

The render configuration uses `data/MEAD_long_new/clip_boundaries.json` relative to the repository root. Update this path in the configuration if you put the subject elsewhere. JAANet preprocessing remains disabled for the CSV-based commands above.

## Training

For a new combined SZ-PAB + CIT-AE experiment, use `arguments/mead_long_new_example.py`, which inherits the model architecture and supplies portable example paths. Install additional training dependencies:

```bash
pip install -r requirements-train.txt
git clone https://github.com/ZhiwenShao/PyTorch-JAANet.git PyTorch-JAANet
```

Download the DISFA teacher checkpoints following the JAANet project instructions and put them in `PyTorch-JAANet/checkpoints/`. These teacher weights are separate from the released talking-head model. Update `jaanet_checkpoints_dir` if necessary. The example enables AU teacher loss, SZ-PAB, the regional attention constraint, and shared CIT-AE. Start a separate output directory:

```bash
python train.py \
  -s "$EMOZONE_ROOT/data/MEAD_long_new" \
  --model_path "$EMOZONE_ROOT/output/MEAD_long_new_new_run" \
  --configs arguments/mead_long_new_example.py \
  --port 6026
```

The reference budget is 7,999 coarse iterations followed by 10,000 fine iterations; the released snapshot is fine iteration 10,000. Training is stochastic and a new run is not guaranteed to reproduce the released tensors. `chkpnt10000.pth` includes training state; rendering uses the separate saved inference files described above.

## Citation

```bibtex
@inproceedings{chen2026emozone,
  title     = {EmoZone-Talker: Regional Semantic Control of Audio-Driven 3DGS Talking Heads via Facial Action Units},
  author    = {Chen, Tingting and Wang, Shaojun and Zhang, Huaye and Jiang, Diqiong and Chen, Chenglizhao},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835650}
}
```

We thank GaussianTalker, 3D Gaussian Splatting, MEAD, OpenFace, and JAANet for their public research resources.
