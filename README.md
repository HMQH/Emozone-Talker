# EmoZone-Talker: Regional Semantic Control of Audio-Driven 3DGS Talking Heads via Facial Action Units

<div align="center">
  <img src="media/teaser.png" alt="Fine-grained AU control and temporal editing results">
  <br>
  [Paper](https://doi.org/10.1145/3767308.3835650) / [Pretrained Models](#pretrained-models) / [Training](#training) / [Inference](#inference)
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

This code is released for non-commercial research and evaluation under [LICENSE.md](LICENSE.md). It builds on [GaussianTalker](https://github.com/joungbinlee/GaussianTalker) and the [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) codebase. The bundled rasterizer retains its original license in `submodules/custom-bg-depth-diff-gaussian-rasterization/LICENSE.md`.

## Setup

A CUDA-capable NVIDIA GPU and a working CUDA 11.7 toolchain are required. The reference environment uses Python 3.8 and PyTorch 1.13.1.

```shell
conda create -n emozone python=3.8 -y
conda activate emozone
pip install -r requirements.txt
pip install -e submodules/custom-bg-depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

Install FFmpeg and ensure `ffmpeg` is available on `PATH`. CUDA extensions must be compiled on the target machine.

## Data and pretrained models

Training and rendering require processed subject data containing camera tracks, Gaussian initialization, images, audio features, AU tracks, and split metadata. Follow the data preparation protocol from [GaussianTalker](https://github.com/joungbinlee/GaussianTalker#data-preparation). Input video is expected at 25 FPS and audio at 16 kHz.

A pretrained weight archive is distributed separately: [download iteration 10,000 models](https://github.com/HMQH/Emozone-Talker/releases/download/weights-v1/emozone-talker-weights-iter10000.zip). Extract it at the repository root to create `weights/<subject>/point_cloud/iteration_10000/`. Model weights are excluded from Git.

A processed subject directory is expected to include the files needed by the selected split and rendering mode, commonly:

```text
data/<subject>/
  gt_imgs/  ori_imgs/  torso_imgs/
  au.csv  aud_ds.npy  aud_train.wav  aud_novel.wav
  bc.jpg  fused.ply  track_params.pt
  transforms_train.json  transforms_val.json
  clip_boundaries.json
```

For CIT-AE, `clip_boundaries.json` must describe contiguous source-frame ranges covering the AU bank. Train and validation windows are constructed separately and must not cross split or clip boundaries.

## Training

`train.py` is the training entry point. The supplied configurations are:

- `arguments/sz_pab_64_dim_1.py`: SZ-PAB configuration.
- `arguments/cit_ae_64_dim_1.py`: CIT-AE `main_scalar` configuration, inheriting the SZ-PAB configuration and enabling 8-frame AU windows.

Example full training run:

```shell
python -u train.py \
  -s data/<subject> \
  --model_path output/cit_ae/<subject> \
  --configs arguments/cit_ae_64_dim_1.py \
  --port 6026
```

The CIT-AE configuration currently contains the reference JAANet checkpoint and clip-manifest paths used by the research setup. Update those paths for your machine and verify the clip manifest matches the AU frame indexing before training. The 8-frame window uses four preceding and three following frames, so it requires lookahead and is not zero-latency causal inference.

To run a baseline without CIT-AE, use the corresponding base configuration and set `au_temporal_mode` to `legacy`. For reproducible experiments, keep the SZ-PAB version, training seed, data split, and training budget fixed while comparing `legacy`, `mean`, `filter`, and `shared` modes.

Training checkpoints are written under `output/<experiment>/point_cloud/`. Deformation network parameters are saved in `deformation.pth`; SZ-PAB region definitions and CIT-AE architecture settings are saved beside the model checkpoint. Use a new output directory for each experiment.

## Inference

`render.py` is the inference entry point. The model directory should contain the requested iteration under `point_cloud/`.

### Self-reconstruction or test split

```shell
python render.py \
  -s data/<subject> \
  -m weights/<subject> \
  --configs arguments/cit_ae_64_dim_1.py \
  --iteration 10000 \
  --batch 8 \
  --skip_train
```

Rendered videos and attention visualizations are written below the model directory, for example `weights/<subject>/test/ours_10000/`.

### Custom audio and AU control

Place the custom WAV, its frame-aligned DeepSpeech feature array, and the AU CSV in the processed subject directory. The audio feature array must have shape `[N,16,29]`. The CSV must contain `AU01_r`, `AU02_r`, `AU04_r`, `AU06_r`, `AU09_r`, and `AU45_r`; AU values may use OpenFace `[0,5]` or normalized `[0,1]` units.

```shell
python render.py \
  -s data/<subject> \
  -m weights/<subject> \
  --configs arguments/cit_ae_64_dim_1.py \
  --iteration 10000 \
  --batch 8 \
  --custom_aud custom_aud.npy \
  --custom_wav custom_aud.wav \
  --custom_au custom_au.csv \
  --skip_train \
  --skip_test
```

For CIT-AE custom rendering, the AU CSV must have exactly one row per rendered audio frame. Set `custom_au_clip_manifest` to a valid manifest describing the custom trajectory, or explicitly enable single-clip mode after confirming the trajectory is one continuous clip. The validation camera path may cycle, but the custom AU timeline must not cycle with it.

The legacy inference path can use `arguments/64_dim_1_transformer.py`. Always use a configuration whose SZ-PAB and CIT-AE architecture settings match the checkpoint.

## Repository layout

```text
arguments/             model and experiment configurations
gaussian_renderer/     differentiable 3DGS rendering
scene/                 data loading, deformation, SZ-PAB, CIT-AE
submodules/            CUDA rasterizer and nearest-neighbor kernels
utils/                 AU windowing and training utilities
examples/              AU-control input template
media/                 paper figures and supplementary demo
train.py               training entry point
render.py              inference entry point
requirements.txt       Python dependencies
```

## Acknowledgements

We thank the authors of GaussianTalker, 3D Gaussian Splatting, and the public datasets and tools used in this work, including MEAD and OpenFace.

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
