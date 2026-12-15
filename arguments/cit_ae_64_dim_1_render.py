"""Render checkpoints trained with both SZ-PAB and CIT-AE enabled."""

# 同时继承 SZ-PAB 与 CIT-AE 的形状、窗口、AU 顺序和 clip 边界配置。
_base_ = './cit_ae_64_dim_1.py'

# 仅清空训练专用参数；shared 编码器和 canonical 区域设置都保留给渲染前向。
TrainingParams = dict(_delete_=True)

# 自定义渲染序列是单个连续片段时，允许无独立边界清单构窗。
ModelParams = dict(
    # The example subject is laid out relative to the repository root.
    validation_source_path='data/MEAD_long_new',
    au_clip_manifest='data/MEAD_long_new/clip_boundaries.json',
    au_allow_single_clip=True,
)
