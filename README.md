# EmoZone-Talker: Regional Semantic Control of Audio-Driven 3DGS Talking Heads via Facial Action Units

[Paper](https://doi.org/10.1145/3767308.3835650) · [Pretrained Model](#pretrained-model) · [Training Video](media/MEAD_long_new.mp4)

EmoZone-Talker combines audio with editable facial Action Unit (AU) trajectories to control local expressions in 3D Gaussian talking heads. It supports expression editing through AU1, AU2, AU4, AU6, and AU9, with AU45 controlling blinking.

![Expression control overview](media/teaser.png)

![Method overview](media/method.png)

![EmoZone-Talker supplementary demo](media/supplementary-video.webp)

[Watch or download the supplementary video with audio](https://github.com/HMQH/Emozone-Talker/raw/refs/heads/main/media/EmoZone-Talker_Supplementary_Video_20261026_22352127.mp4)

## Installation

The reference environment uses Python 3.8, PyTorch 1.13.1, and CUDA 11.7. Install FFmpeg and Git LFS, then clone the repository:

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
```

## Pretrained Model

The [released weights](weights/MEAD_long_new) are the iteration-10,000 checkpoint trained on [MEAD_long_new.mp4](media/MEAD_long_new.mp4). This subject video is 480×480 at 25 FPS and lasts 4 minutes 2.4 seconds. Of its 6,060 frames, frames 0–5,508 are used for training and 5,509–6,059 for validation.

[Download the training source video](https://github.com/HMQH/Emozone-Talker/raw/refs/heads/cit-ae-sz-pab-update/media/MEAD_long_new.mp4)

The weights are stored in Git LFS and downloaded by `git lfs pull` during installation. To download only this model from an existing checkout:

```bash
git lfs pull --include="weights/MEAD_long_new/**"
```

Keep the complete model directory together. Rendering uses the files under `point_cloud/iteration_10000/`; `chkpnt10000.pth` contains the training checkpoint. The source video is included, while processed images, audio features, and camera parameters must be prepared separately with the original frame order and split.

## Data Preparation

Follow the [GaussianTalker data preparation guide](https://github.com/joungbinlee/GaussianTalker#data-preparation) to prepare subject images, audio features, and camera parameters. Prepare an aligned AU CSV with columns `AU01_r`, `AU02_r`, `AU04_r`, `AU06_r`, `AU09_r`, and `AU45_r`.

Update the dataset paths and clip boundaries in the configuration for your subject. For sequences assembled from multiple clips, provide a clip manifest to keep temporal AU windows within each clip.

## Usage

Set the paths to your processed subject and model directory:

```bash
export SUBJECT_DIR=/absolute/path/to/processed_subject
export MODEL_DIR=/absolute/path/to/model
```

Train using the example configuration, after updating its subject paths and the JAANet checkpoint directory. Training with AU teacher loss requires [JAANet](https://github.com/ZhiwenShao/PyTorch-JAANet) and its DISFA checkpoints, plus `pip install -r requirements-train.txt`.

```bash
python train.py \
  -s "$SUBJECT_DIR" \
  --model_path "$MODEL_DIR" \
  --configs arguments/mead_long_new_example.py
```

For the released model, set `SUBJECT_DIR` to the matching processed data and `MODEL_DIR` to `weights/MEAD_long_new`. Update the subject paths in the render configuration if your data is stored elsewhere:

```bash
python render.py \
  -s "$SUBJECT_DIR" \
  --model_path "$MODEL_DIR" \
  --configs arguments/cit_ae_64_dim_1_render.py \
  --iteration 10000 \
  --skip_train
```

For custom driving, add `--custom_aud`, `--custom_wav`, and `--custom_au` with absolute paths to aligned audio features, WAV audio, and AU CSV inputs. Use `--skip_train --skip_test` for custom output only. The camera sequence determines the rendered duration; align the custom inputs with that sequence.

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

## License and Acknowledgements

This code follows the non-commercial research and evaluation terms in [LICENSE.md](LICENSE.md). We thank GaussianTalker, 3D Gaussian Splatting, MEAD, OpenFace, and JAANet for their public research resources. Third-party dependencies retain their own licenses.
