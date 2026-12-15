# 创新点一训练配置：64维条件 token、2个注意力头、1层 Transformer。
# 这里的网络形状必须与渲染时一致；渲染入口会在配置合并后设置 only_infer=True。
ModelHiddenParams = dict(
    kplanes_config = {
     'grid_dimensions': 2,
     'input_coordinate_dim': 3,
     'output_coordinate_dim': 32,
     'resolution': [64, 64, 64]
    },
    multires = [1,2],
    defor_depth = 2,
    net_width = 128,
    plane_tv_weight = 0.0002,
    time_smoothness_weight = 0.001,
    l1_time_planes =  0.0001,
    no_do=False,
    no_dshs=False,
    no_ds=False,
    empty_voxel=False,
    render_process=False,
    static_mlp=False,
    only_infer=False,
    d_model=64,
    n_head=2,
    drop_prob=0.2,
    ffn_hidden=128,
    n_layer=1,
    train_tri_plane=True,
)
# coarse 先学习 canonical 几何，fine 再学习动态变形；学习率与增密设置属于训练预算。
OptimizationParams = dict(
    dataloader=True,
    densify_from_iter =1000,
    densification_interval = 100,
    iterations = 10000,
    #训练batch
    batch_size=32,
    coarse_iterations = 7999,
    densify_until_iter = 7000,
    opacity_threshold_coarse = 0.005,
    opacity_threshold_fine_init = 0.005,
    opacity_threshold_fine_after = 0.005,
    densify_grad_threshold_coarse = 0.001,
    lip_fine_tuning = True,
    depth_fine_tuning = True,
    deformation_lr_final = 0.00001,
    deformation_lr_init = 0.0001,
    split_gs_in_fine_stage=False,
    canonical_tri_plane_factor_list=["opacity","shs"], #["scales","rotations","opacity","shs"]
)
# 同时启用区域偏置与逐帧 RAAR，使用固定 canonical ROI；debug_attn 只控制诊断输出。
ModelHiddenParams.update(use_sz_pab=True, use_attention_constraint=True, sz_pab_init=0.0, sz_region_mode="canonical", sz_loss_mode="per_frame", debug_attn=True)
# RAAR 系数为0.001，要求目标条件组的区域注意力至少领先0.05；保留唇部/深度微调。
OptimizationParams.update(attn_constraint_weight=0.001, attn_constraint_margin=0.05, lip_fine_tuning=True, depth_fine_tuning=True)
# 固定 long_new 数据来源并启用 AU1/2/4/6/9 五路逐帧条件输入。
ModelParams = dict(validation_source_path="/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new", use_au_au1=True, use_au_au2=True, use_au_au4=True, use_au_eye=True, use_au_nose=True)
# JAANet 是渲染图像的 AU 监督提取器；它的 AU loss 与注意力上的 RAAR 是两项不同损失。
# checkpoint_iterations 指定额外的续训检查点，独立于 point_cloud 目录的模型保存。
TrainingParams = dict(use_au_loss=True, au_loss_weight=0.1, au_extractor_type="jaanet", jaanet_dataset="DISFA", jaanet_checkpoints_dir="/data/CTT/GaussianTalker_AU_loss--_att_constraint/PyTorch-JAANet/checkpoints", checkpoint_iterations=list(range(1000, 10001, 1000)))
