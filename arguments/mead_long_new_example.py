"""Portable training configuration for the released MEAD_long_new example."""
_base_ = './cit_ae_64_dim_1.py'

ModelParams = dict(
    validation_source_path='data/MEAD_long_new',
    au_clip_manifest='data/MEAD_long_new/clip_boundaries.json',
    au_allow_single_clip=False,
)
TrainingParams = dict(jaanet_checkpoints_dir='PyTorch-JAANet/checkpoints')
