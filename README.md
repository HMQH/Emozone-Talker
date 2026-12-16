# EmoZone-Talker: Regional Semantic Control of Audio-Driven 3DGS Talking Heads via Facial Action Units

EmoZone-Talker combines audio with editable facial Action Unit (AU) trajectories to control local expressions in 3D Gaussian talking heads. It supports expression editing through AU1, AU2, AU4, AU6, and AU9, with AU45 controlling blinking.

## Installation

The reference environment uses Python 3.8, PyTorch 1.13.1, and CUDA 11.7. Install FFmpeg and run the following commands from the repository root:

```bash
conda create -n emozone python=3.8 -y
conda activate emozone
pip install -r requirements.txt
pip install -e submodules/custom-bg-depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

## Data Preparation

Follow the [GaussianTalker data preparation guide](https://github.com/joungbinlee/GaussianTalker#data-preparation) to prepare subject images, audio features, and camera parameters. Prepare an aligned AU CSV with columns `AU01_r`, `AU02_r`, `AU04_r`, `AU06_r`, `AU09_r`, and `AU45_r`.

Update the dataset paths and clip boundaries in the configuration for your subject. For sequences assembled from multiple clips, provide a clip manifest to keep temporal AU windows within each clip.

## Usage

Set the paths to your processed subject and model directory:

```bash
export SUBJECT_DIR=/absolute/path/to/processed_subject
export MODEL_DIR=/absolute/path/to/model
```

Train using the provided configuration, after updating its subject paths and the JAANet checkpoint directory. Training with AU teacher loss requires [JAANet](https://github.com/ZhiwenShao/PyTorch-JAANet) and its DISFA checkpoints.

```bash
python train.py \
  -s "$SUBJECT_DIR" \
  --model_path "$MODEL_DIR" \
  --configs arguments/cit_ae_64_dim_1.py
```

Render a trained model using a configuration that matches its training settings:

```bash
python render.py \
  -s "$SUBJECT_DIR" \
  --model_path "$MODEL_DIR" \
  --configs arguments/cit_ae_64_dim_1.py \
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
