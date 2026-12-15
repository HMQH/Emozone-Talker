"""Render SZ-PAB checkpoints with the same model settings used for training."""

# 渲染复用训练时的 SZ-PAB 网络/区域设置，避免手工复制参数后两端不一致。
_base_ = './sz_pab_64_dim_1.py'

# render.py 不注册 use_au_loss 等训练参数；_delete_ 清空继承项，不关闭模型模块。
TrainingParams = dict(_delete_=True)
