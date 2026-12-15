"""Train the combined SZ-PAB and CIT-AE model."""

# 继承创新点一的网络、AU 输入、优化与损失设置，所以本配置训练的是 SZ-PAB+CIT-AE。
# 使用 MMCV 原生继承，避免配置被复制到临时目录后，相对 runpy 路径失效。
_base_ = './sz_pab_64_dim_1.py'

ModelHiddenParams = dict(
    # shared 才是完整 CIT-AE：逐通道时序卷积 -> 共享编码 -> 五个 AU token。
    au_temporal_mode='shared',
    # 窗口中心索引为4，包含前4帧和后3帧；训练和渲染必须保持相同窗口定义。
    au_window_size=8,
    au_temporal_hidden=128,
    au_shared_dim=64,
)
ModelParams = dict(
    # 按验证划分独立构窗，clip 清单防止不同原始视频片段之间串接时序上下文。
    eval=True,
    au_clip_manifest=(
        '/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/'
        'MEAD_long_new/clip_boundaries.json'),
    custom_au_clip_manifest='',
    # 默认不把缺少边界信息的多片段序列擅自当作单片段处理。
    au_allow_single_clip=False,
)
