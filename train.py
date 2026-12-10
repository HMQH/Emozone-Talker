#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import random
import os, sys
import torch
import torch.nn.functional as F
from random import randint
#0116新增
from utils.loss_utils import l1_loss, ssim, au_rmse_loss
from gaussian_renderer import network_gui, render_from_batch
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, ModelHiddenParams
from torch.utils.data import DataLoader
from utils.timer import Timer
from utils.loader_utils import FineSampler, get_stamp_list
import lpips
import copy
import wandb

to8b = lambda x : (255*np.clip(x.cpu().numpy(),0,1)).astype(np.uint8)

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

from utils.loss_utils import VGGPerceptualLoss

# 本脚本是 TalkingGaussians 的主训练脚本：
# - 构建场景 Scene 与高斯模型 GaussianModel；
# - 先 coarse 阶段训练，再 fine 阶段微调；
# - 在训练过程中进行渲染、计算各类损失、densify/prune 高斯点，并定期保存模型与 log。

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vgg_perceptual_loss = VGGPerceptualLoss().to(device)

def get_au_loss_weight(iteration, train_iter, args):
    # AU loss 权重调度：
    # - constant: 固定权重（默认，保持原有行为）
    # - linear/cosine: 先 warmup（可为 0），再逐步增大到目标权重
    if args is None:
        return 0.0
    schedule = getattr(args, "au_loss_schedule", "constant")
    target = getattr(args, "au_loss_weight", 0.1)
    if schedule == "constant":
        return target

    warmup_iters = max(0, int(getattr(args, "au_loss_warmup_iters", 0)))
    ramp_iters = max(0, int(getattr(args, "au_loss_ramp_iters", 0)))
    min_weight = float(getattr(args, "au_loss_min_weight", 0.0))

    if iteration <= warmup_iters:
        return min_weight
    if ramp_iters <= 0:
        return target

    t = min((iteration - warmup_iters) / float(ramp_iters), 1.0)
    if schedule == "cosine":
        t = 0.5 * (1.0 - np.cos(np.pi * t))
    # linear or cosine
    return min_weight + t * (target - min_weight)

def scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                         checkpoint_iterations, checkpoint, debug_from,
                         gaussians, scene, stage, tb_writer, train_iter, timer, use_wandb=False,
                         full_args=None):
    """
    单个阶段（coarse / fine）的训练主循环。
    - dataset / scene / gaussians: 数据与场景/高斯点模型
    - opt: 优化相关超参（迭代次数、学习率、densify/prune 参数等）
    - hyper: 隐藏层等结构超参
    - pipe: 渲染管线配置
    - stage: 'coarse' 或 'fine'
    - train_iter: 本阶段训练的总迭代次数
    """
    first_iter = 0
    # 设置优化器、学习率调度等
    gaussians.training_setup(opt)
    # 如指定了 checkpoint，则从断点恢复训练
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        # 新添加：打印断点加载后的first_iter类型
        print(f"[断点续训] 加载的first_iter: {first_iter}, 类型: {type(first_iter)}")


    # fine 阶段从头开始时，将部分 MLP 放到 CPU（原项目的显存优化策略）
    if stage == "fine" and first_iter == 0:
        gaussians.mlp2cpu()

    # 3.15新添加同步损失：fine 阶段且启用时加载 SyncNet（复用 eval 脚本环境）
    syncnet = None
    wav_path_sync = None
    if stage == "fine" and getattr(full_args, "use_sync_loss", False):
        from utils.sync_loss import load_syncnet, get_sync_loss_skip_reason
        syncnet = load_syncnet(getattr(full_args, "syncnet_model_path", None))
        if syncnet is not None:
            src = getattr(dataset, "source_path", None) or getattr(dataset, "_source_path", "")
            if src:
                for name in ("aud_train.wav", "aud.wav"):
                    p = os.path.join(src, name)
                    if os.path.isfile(p):
                        wav_path_sync = p
                        break
            if wav_path_sync:
                print(f"[Sync Loss] 已启用，wav={wav_path_sync}")
            else:
                print(f"[Sync Loss] 未找到 aud_train.wav/aud.wav，同步损失禁用")
                syncnet = None
        else:
            print(f"[Sync Loss] SyncNet 加载失败: {get_sync_loss_skip_reason()}")
        #3.15新添加结束
    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_psnr_for_log = 0.0

    final_iter = train_iter

    progress_bar = tqdm(range(first_iter, final_iter), desc="Training progress")
    first_iter += 1
    # 训练/测试相机（即视角）
    test_cams = scene.getTestCameras()
    train_cams = scene.getTrainCameras()

    # 是否使用 DataLoader：不使用时就手动从列表里随机采样 camera
    if not viewpoint_stack and not opt.dataloader:
        viewpoint_stack = [i for i in train_cams]
        temp_list = copy.deepcopy(viewpoint_stack)

    batch_size = opt.batch_size
    # coarse 阶段一般 batch_size=1，逐帧优化几何
    if stage == 'coarse':batch_size=1

    # ===== 0117AU Loss 变量初始化（两个阶段都需要）=====
    #0128
    au_extractor = None
    gt_au_dict = None  # 改为字典：uid -> AU array [12] 或 [41] 或 [K]（选中的 AU）
    au_target_list = []  # 保留，但直接等于 graphau_au_list / opengraphau_au_list / jaanet_au_list
    au_extractor_type = None  # "me_graphau" 或 "opengraphau" 或 "jaanet"
    au_select_indices = None  # OpenGraphAU 选择的 AU 索引列表（None 表示使用所有）
    au_loss_enabled = False  # 标记 AU loss 是否真正启用
    au_loss_failure_reasons = []  # 记录失败原因

    # ===== 0117AU Loss 初始化逻辑（两个阶段都执行，但只在 coarse 阶段显示详细状态）=====
    if full_args is not None and getattr(full_args, "use_au_loss", False):
        au_extractor_type = getattr(full_args, "au_extractor_type", "me_graphau")

        if au_extractor_type == "me_graphau":
            # 原有的 ME-GraphAU 逻辑
            # ME-GraphAU 不需要索引选择，au_select_indices 保持为 None
            try:
                from utils.graphau_extractor import GraphAUExtractor
                # BP4D 输出 AU 顺序（固定）
                graphau_au_list = [
                    "AU01",
                    "AU02",
                    "AU04",
                    "AU06",
                    "AU07",
                    "AU10",
                    "AU12",
                    "AU14",
                    "AU15",
                    "AU17",
                    "AU23",
                    "AU24",
                ]
                # 权重路径：在这里写死（按优先顺序选择存在的权重）
                weights_candidates = [
                    "/home/ctt/ME-GraphAU/checkpoints/MEFARG_resnet50_BP4D_fold1.pth",
                    "/home/ctt/ME-GraphAU/checkpoints/MEFARG_resnet50_BP4D_fold2.pth",
                    "/home/ctt/ME-GraphAU/checkpoints/MEFARG_resnet50_BP4D_fold3.pth",
                ]
                weights_path = next((p for p in weights_candidates if os.path.exists(p)), None)
                if weights_path is None:
                    au_loss_failure_reasons.append("未找到 GraphAU 权重文件（检查路径是否存在）")
                    if stage == "coarse":
                        print("[WARN] No GraphAU weights found, AU loss disabled.")
                else:
                    try:
                        au_extractor = GraphAUExtractor(
                            weights_path=weights_path, au_list=graphau_au_list, device=device.type
                        )
                        if stage == "coarse":
                            print(f"[INFO] GraphAU extractor loaded successfully from: {weights_path}")
                    except Exception as e:
                        au_loss_failure_reasons.append(f"GraphAU 提取器初始化失败: {str(e)}")
                        if stage == "coarse":
                            print(f"[WARN] Failed to create GraphAU extractor: {e}, AU loss disabled.")
                        au_extractor = None

                # 在训练开始前，对所有训练视角的 GT 图像提取 AU
                if au_extractor is not None:
                    try:
                        train_cams = scene.getTrainCameras()
                        if stage == "coarse":
                            print(f"[INFO] 开始提取 GT AU（共 {len(train_cams)} 个训练视角）...")

                        gt_au_dict = {}
                        with torch.no_grad():
                            for cam in tqdm(train_cams, desc="Extracting GT AU", disable=(stage != "coarse")):
                                # cam.original_image 是 [3, H, W]，值域 [0, 1]
                                gt_image = cam.original_image.unsqueeze(0).to(device)  # [1, 3, H, W]
                                gt_au = au_extractor(gt_image)  # [1, 12]
                                gt_au_dict[cam.uid] = gt_au.squeeze(0).cpu().numpy().astype(np.float32)  # [12]

                        if stage == "coarse":
                            print(f"[INFO] GT AU 提取完成，共 {len(gt_au_dict)} 个视角")
                            print(f"[INFO] GT AU 形状: [12] per camera（ME-GraphAU 标准输出）")
                        au_target_list = graphau_au_list  # 直接用 GraphAU 的 12 个 AU
                        au_loss_enabled = True
                    except Exception as e:
                        au_loss_failure_reasons.append(f"提取 GT AU 失败: {str(e)}")
                        if stage == "coarse":
                            print(f"[WARN] Failed to extract GT AU: {e}, AU loss disabled.")
                        au_extractor = None
                        gt_au_dict = None
            except Exception as e:
                au_loss_failure_reasons.append(f"导入或初始化 ME-GraphAU 提取器失败: {str(e)}")
                if stage == "coarse":
                    print(f"[WARN] Failed to init ME-GraphAU extractor: {e}, AU loss disabled.")
                au_extractor = None
                gt_au_dict = None

        elif au_extractor_type == "opengraphau":
            # 新增：OpenGraphAU 逻辑
            try:
                from utils.opengraphau_extractor import OpenGraphAUExtractor, OPENGRAHPAU_AU_NAMES

                # 解析要选择的 AU 索引
                au_select_indices_str = getattr(full_args, "au_select_indices", "")
                if au_select_indices_str:
                    au_select_indices = [int(x.strip()) for x in au_select_indices_str.split(",") if x.strip()]
                    # 验证索引范围
                    au_select_indices = [idx for idx in au_select_indices if 0 <= idx < 41]
                    if not au_select_indices:
                        au_loss_failure_reasons.append("--au_select_indices 中没有有效的索引（0-40）")
                        if stage == "coarse":
                            print("[WARN] No valid AU indices, AU loss disabled.")
                        au_extractor = None
                        au_select_indices = None
                    else:
                        au_target_list = [OPENGRAHPAU_AU_NAMES[idx] for idx in au_select_indices]
                        if stage == "coarse":
                            print(f"[INFO] 选择的 AU: {au_target_list} (索引: {au_select_indices})")
                else:
                    # 如果未指定，使用所有 41 个 AU
                    au_select_indices = list(range(41))
                    au_target_list = OPENGRAHPAU_AU_NAMES
                    if stage == "coarse":
                        print("[INFO] 未指定 --au_select_indices，将比较所有 41 个 AU")

                # 创建 OpenGraphAU 提取器（权重路径、backbone、stage 都固定在 opengraphau_extractor.py 中）
                try:
                    au_extractor = OpenGraphAUExtractor(device=device.type)
                    if stage == "coarse":
                        print(f"[INFO] OpenGraphAU extractor loaded successfully")
                        print(f"[INFO] Backbone: resnet50, Stage: 2 (固定)")
                except Exception as e:
                    au_loss_failure_reasons.append(f"OpenGraphAU 提取器初始化失败: {str(e)}")
                    if stage == "coarse":
                        print(f"[WARN] Failed to create OpenGraphAU extractor: {e}, AU loss disabled.")
                    au_extractor = None

                # 提取 GT AU（与 ME-GraphAU 逻辑类似，但需要处理索引选择）
                if au_extractor is not None:
                    try:
                        train_cams = scene.getTrainCameras()
                        if stage == "coarse":
                            print(f"[INFO] 开始提取 GT AU（共 {len(train_cams)} 个训练视角）...")

                        gt_au_dict = {}
                        with torch.no_grad():
                            for cam in tqdm(train_cams, desc="Extracting GT AU", disable=(stage != "coarse")):
                                gt_image = cam.original_image.unsqueeze(0).to(device)  # [1, 3, H, W]
                                gt_au_full = au_extractor(gt_image)  # [1, 41]
                                gt_au_full = gt_au_full.squeeze(0).cpu().numpy().astype(np.float32)  # [41]

                                # 如果指定了索引，只保留选中的 AU
                                if au_select_indices and len(au_select_indices) < 41:
                                    gt_au_selected = gt_au_full[au_select_indices]  # [K]
                                    gt_au_dict[cam.uid] = gt_au_selected
                                else:
                                    gt_au_dict[cam.uid] = gt_au_full

                        if stage == "coarse":
                            print(f"[INFO] GT AU 提取完成，共 {len(gt_au_dict)} 个视角")
                            if au_select_indices and len(au_select_indices) < 41:
                                print(f"[INFO] GT AU 形状: [{len(au_select_indices)}] per camera（选择了 {len(au_select_indices)} 个 AU）")
                            else:
                                print(f"[INFO] GT AU 形状: [41] per camera（所有 AU）")

                        au_loss_enabled = True
                    except Exception as e:
                        au_loss_failure_reasons.append(f"提取 GT AU 失败: {str(e)}")
                        if stage == "coarse":
                            print(f"[WARN] Failed to extract GT AU: {e}, AU loss disabled.")
                        au_extractor = None
                        gt_au_dict = None
            except Exception as e:
                au_loss_failure_reasons.append(f"导入或初始化 OpenGraphAU 提取器失败: {str(e)}")
                if stage == "coarse":
                    print(f"[WARN] Failed to init OpenGraphAU extractor: {e}, AU loss disabled.")
                au_extractor = None
                gt_au_dict = None
                au_select_indices = None
        elif au_extractor_type == "jaanet":
            # 新增：JAANet 逻辑
            try:
                from utils.jaanet_extractor import (
                    JaaNetExtractor,
                    JAANET_BP4D_AU_LIST,
                    JAANET_DISFA_AU_LIST,
                )

                jaanet_dataset = getattr(full_args, "jaanet_dataset", "DISFA")
                jaanet_version = getattr(full_args, "jaanet_version", "v1")
                jaanet_epoch = getattr(full_args, "jaanet_epoch", -1)
                jaanet_checkpoints_dir = getattr(
                    full_args,
                    "jaanet_checkpoints_dir",
                    os.path.join("PyTorch-JAANet", "checkpoints"),
                )
                epoch_val = None if jaanet_epoch < 0 else int(jaanet_epoch)

                # 根据数据集设置 AU 列表（主要用于日志展示）
                ds_upper = str(jaanet_dataset).upper()
                if ds_upper == "BP4D":
                    au_target_list = JAANET_BP4D_AU_LIST
                elif ds_upper == "DISFA":
                    au_target_list = JAANET_DISFA_AU_LIST
                else:
                    au_loss_failure_reasons.append(
                        f"不支持的 JAANet 数据集类型: {jaanet_dataset}"
                    )
                    if stage == "coarse":
                        print(
                            f"[WARN] Unsupported JAANet dataset: {jaanet_dataset}, AU loss disabled."
                        )
                    au_extractor = None
                    gt_au_dict = None
                if au_target_list:
                    try:
                        au_extractor = JaaNetExtractor(
                            checkpoints_dir=jaanet_checkpoints_dir,
                            dataset=jaanet_dataset,
                            device=device.type,
                            version=jaanet_version,
                            epoch=epoch_val,
                        )
                        if stage == "coarse":
                            print(
                                f"[INFO] JAANet extractor loaded successfully "
                                f"(dataset={jaanet_dataset}, version={jaanet_version}, "
                                f"checkpoints_dir={jaanet_checkpoints_dir})"
                            )
                    except Exception as e:
                        au_loss_failure_reasons.append(
                            f"JAANet 提取器初始化失败: {str(e)}"
                        )
                        if stage == "coarse":
                            print(
                                f"[WARN] Failed to create JAANet extractor: {e}, AU loss disabled."
                            )
                        au_extractor = None
                        gt_au_dict = None

                # 提取 GT AU（与 GraphAU/OpenGraphAU 逻辑类似）
                if au_extractor is not None:
                    try:
                        train_cams = scene.getTrainCameras()
                        if stage == "coarse":
                            print(
                                f"[INFO] 开始提取 JAANet GT AU（共 {len(train_cams)} 个训练视角）..."
                            )

                        gt_au_dict = {}
                        with torch.no_grad():
                            for cam in tqdm(
                                train_cams,
                                desc="Extracting GT AU (JAANet)",
                                disable=(stage != "coarse"),
                            ):
                                gt_image = (
                                    cam.original_image.unsqueeze(0).to(device)
                                )  # [1, 3, H, W]
                                gt_au = au_extractor(gt_image)  # [1, K]
                                gt_au_dict[cam.uid] = (
                                    gt_au.squeeze(0)
                                    .cpu()
                                    .numpy()
                                    .astype(np.float32)
                                )  # [K]

                        if stage == "coarse":
                            print(
                                f"[INFO] JAANet GT AU 提取完成，共 {len(gt_au_dict)} 个视角"
                            )
                            print(
                                f"[INFO] JAANet GT AU 形状: [{len(au_target_list)}] per camera"
                            )
                        au_loss_enabled = True
                    except Exception as e:
                        au_loss_failure_reasons.append(
                            f"使用 JAANet 提取 GT AU 失败: {str(e)}"
                        )
                        if stage == "coarse":
                            print(
                                f"[WARN] Failed to extract GT AU with JAANet: {e}, AU loss disabled."
                            )
                        au_extractor = None
                        gt_au_dict = None
            except Exception as e:
                au_loss_failure_reasons.append(
                    f"导入或初始化 JAANet 提取器失败: {str(e)}"
                )
                if stage == "coarse":
                    print(
                        f"[WARN] Failed to init JAANet extractor: {e}, AU loss disabled."
                    )
                au_extractor = None
                gt_au_dict = None
        else:
            au_loss_failure_reasons.append(f"不支持的 AU 提取器类型: {au_extractor_type}")
            if stage == "coarse":
                print(f"[WARN] Unsupported AU extractor type: {au_extractor_type}")
            au_extractor = None
            gt_au_dict = None
            au_select_indices = None

    # 最终检查：显示 AU loss 状态（仅在 coarse 阶段显示一次）
    if stage == "coarse" and full_args is not None:
        use_au_loss_flag = getattr(full_args, "use_au_loss", False)

        if use_au_loss_flag:
            if au_loss_enabled:
                print("\n" + "="*80)
                print("[✓ 成功] AU Loss 已启用，训练将使用 AU loss")
                print("="*80)
                print(f"  - AU 提取器类型: {au_extractor_type}")
                print(f"  - AU 提取器: 已加载")
                if gt_au_dict is not None:
                    print(f"  - GT AU 数据: 字典，共 {len(gt_au_dict)} 个视角")
                    if au_extractor_type == "opengraphau":
                        if au_select_indices and len(au_select_indices) < 41:
                            print(f"  - AU 数量: {len(au_select_indices)}（从 41 个中选择）")
                            from utils.opengraphau_extractor import OPENGRAHPAU_AU_NAMES
                            print(f"  - 选择的 AU: {[OPENGRAHPAU_AU_NAMES[i] for i in au_select_indices]}")
                        else:
                            print(f"  - AU 数量: 41（OpenGraphAU 标准输出）")
                    else:
                        print(f"  - AU 数量: 12（ME-GraphAU 标准输出）")
                else:
                    print(f"  - GT AU 数据: N/A")
                    print(f"  - AU 数量: N/A")
                # 打印 AU loss 权重调度策略详情
                schedule = getattr(full_args, 'au_loss_schedule', 'constant')
                target_weight = getattr(full_args, 'au_loss_weight', 0.1)
                min_weight = getattr(full_args, 'au_loss_min_weight', 0.0)
                warmup_iters = getattr(full_args, 'au_loss_warmup_iters', 0)
                ramp_iters = getattr(full_args, 'au_loss_ramp_iters', 0)
                print(f"  - AU loss 权重调度策略: {schedule}")
                print(f"  - AU loss 目标权重: {target_weight}")
                if schedule != "constant":
                    print(f"  - AU loss 最小权重: {min_weight}")
                    print(f"  - AU loss warmup 迭代数: {warmup_iters}")
                    print(f"  - AU loss ramp 迭代数: {ramp_iters}")
                    print(f"  - 权重变化: {min_weight} → (warmup {warmup_iters} iters) → ({schedule} ramp {ramp_iters} iters) → {target_weight}")
                print("="*80 + "\n")
                sys.stdout.flush()  # 确保输出立即刷新
            else:
                print("\n" + "="*80)
                print("[⚠️  重要提示] AU Loss 未启用，当前训练将不使用 AU loss")
                print("="*80)
                if au_loss_failure_reasons:
                    print("失败原因：")
                    for i, reason in enumerate(au_loss_failure_reasons, 1):
                        print(f"  {i}. {reason}")
                else:
                    print("失败原因：未知错误")
                sys.stdout.flush()  # 确保输出立即刷新
        else:
            print("\n[INFO] AU Loss 未启用（未使用 --use_au_loss 参数）\n")
            sys.stdout.flush()  # 确保输出立即刷新

    print("data loading done")
    if opt.dataloader:
        viewpoint_stack = scene.getTrainCameras()
        if opt.custom_sampler is not None:
            sampler = FineSampler(viewpoint_stack)
            viewpoint_stack_loader = DataLoader(viewpoint_stack, batch_size=batch_size,sampler=sampler,num_workers=32,collate_fn=list, drop_last = True)
            random_loader = False
        else:
            viewpoint_stack_loader = DataLoader(viewpoint_stack, batch_size=batch_size,shuffle=True,num_workers=32,collate_fn=list, drop_last = True)
            random_loader = True
        loader = iter(viewpoint_stack_loader)

    # “零时间戳”初始化：coarse 阶段中只用某个时间戳的帧初始化点云
    if stage == "coarse" and opt.zerostamp_init:
        load_in_memory = True
        temp_list = get_stamp_list(viewpoint_stack,0)
        viewpoint_stack = temp_list.copy()
    else:
        load_in_memory = False


    # =========================
    # 主训练循环
    # =========================
    for iteration in range(first_iter, final_iter+1):   # 여기부터 iteration 시작
        # if network_gui.conn == None:
        #     network_gui.try_connect()
        # while network_gui.conn != None:
        #     try:
        #         net_image_bytes = None
        #         custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer, ts = network_gui.receive()
        #         if custom_cam != None:
        #             net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer, stage=stage, cam_type=scene.dataset_type)["render"]
        #             import pdb;pdb.set_trace()
        #             net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
        #         network_gui.send(net_image_bytes, dataset.source_path)
        #         if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
        #             break
        #     except Exception as e:
        #         network_gui.conn = None
        # 3.5新添加调试信息：每 1000 iter 打印一次（原每 100 iter 打印 optimizer 等，减少 I/O）
        if iteration % 1000 == 0:
            print(f"[训练] Iteration: {iteration}")
        iter_start.record()

        # 根据当前 iteration 更新学习率
        gaussians.update_learning_rate(iteration)

        # 每 1000 iter 提升一次球谐函数 SH 的阶数，逐步增加表示能力
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()


        # -------------------------
        # 采样一批 camera 作为本次训练 batch
        # -------------------------
        if opt.dataloader and not load_in_memory:
            try:
                viewpoint_cams = next(loader)
            except StopIteration:
                print("reset dataloader into random dataloader.")
                if not random_loader:
                    viewpoint_stack_loader = DataLoader(viewpoint_stack, batch_size=opt.batch_size,shuffle=True,num_workers=32,collate_fn=list)
                    random_loader = True
                loader = iter(viewpoint_stack_loader)

        else:
            idx = 0
            viewpoint_cams = []

            while idx < batch_size :

                viewpoint_cam = viewpoint_stack.pop(randint(0,len(viewpoint_stack)-1))
                if not viewpoint_stack :
                    viewpoint_stack =  temp_list.copy()
                viewpoint_cams.append(viewpoint_cam)
                idx +=1
            if len(viewpoint_cams) == 0:
                continue

        # debug：从某个指定 iter 开始打开 pipe.debug，便于排查异常
        if (iteration - 1) == debug_from:
            pipe.debug = True

        random_color = False

        # 使用当前高斯场景渲染一批视角，得到合成图像、GT、深度、mask 等
        output = render_from_batch(viewpoint_cams, gaussians, pipe, random_color, stage=stage, batch_size=batch_size, canonical_tri_plane_factor_list=opt.canonical_tri_plane_factor_list,iteration=iteration)

        image_tensor=output["rendered_image_tensor"]
        gt_image_tensor=output["gt_tensor"]
        visibility_filter=output["visibility_filter_tensor"]
        radii=output["radii"]
        viewspace_point_tensor_list=output["viewspace_point_tensor_list"]
        viewspace_point_tensor = viewspace_point_tensor_list[0]
        # -------------------------
        # 损失函数：L1 + 感知损失 + SSIM（以及可选的 lips / depth loss）
        # -------------------------
        Ll1 = l1_loss(image_tensor, gt_image_tensor[:,:3,:,:])

        psnr_ = psnr(image_tensor, gt_image_tensor).mean().double()
        perceptual_loss = vgg_perceptual_loss(image_tensor, gt_image_tensor[:,:3,:,:])

        ssim_loss = ssim(image_tensor,gt_image_tensor)

        loss = 0.8 * Ll1 + 0.01* perceptual_loss + 0.2 * (1.0-ssim_loss)
#0128

        au_loss = None
        if stage == "fine" and au_extractor is not None and gt_au_dict is not None:
            pred_au_batch = au_extractor(image_tensor)  # [B, 12] 或 [B, 41]

            # 从字典中获取 GT AU（用 cam.uid 作为 key）
            gt_au_batch_list = []
            for cam in viewpoint_cams:
                if cam.uid in gt_au_dict:
                    gt_au_batch_list.append(gt_au_dict[cam.uid])
                else:
                    # 如果找不到，用零向量（不应该发生，但容错）
                    if iteration % 1000 == 0:  # 避免打印太多
                        print(f"[WARN] cam.uid={cam.uid} not found in gt_au_dict, using zeros")
                    # 根据提取器类型和选择的索引确定维度
                    if au_extractor_type == "opengraphau":
                        if au_select_indices and len(au_select_indices) < 41:
                            gt_au_batch_list.append(np.zeros(len(au_select_indices), dtype=np.float32))
                        else:
                            gt_au_batch_list.append(np.zeros(41, dtype=np.float32))
                    elif au_extractor_type == "jaanet":
                        # JAANet 维度取决于数据集：BP4D=12, DISFA=8
                        jaanet_dataset = getattr(full_args, "jaanet_dataset", "DISFA")
                        au_dim = 12 if str(jaanet_dataset).upper() == "BP4D" else 8
                        gt_au_batch_list.append(np.zeros(au_dim, dtype=np.float32))
                    else:
                        # me_graphau 默认 12 维
                        gt_au_batch_list.append(np.zeros(12, dtype=np.float32))

            gt_au_batch = torch.from_numpy(np.stack(gt_au_batch_list)).float().to(device)  # [B, K]

            # 如果使用 OpenGraphAU 且指定了索引，需要从 pred_au_batch 中选择对应的 AU
            if au_extractor_type == "opengraphau" and au_select_indices and len(au_select_indices) < 41:
                pred_au_batch = pred_au_batch[:, au_select_indices]  # [B, 41] -> [B, K]

            # 计算 loss（两边维度一致）
            au_loss = au_rmse_loss(pred_au_batch, gt_au_batch)
            au_weight = get_au_loss_weight(iteration, train_iter, full_args)
            loss = loss + au_weight * au_loss

            # 定期打印 AU loss 权重调试信息（每 500 iter 或关键节点）
            schedule = getattr(full_args, 'au_loss_schedule', 'constant')
            warmup_iters = getattr(full_args, 'au_loss_warmup_iters', 0)
            ramp_iters = getattr(full_args, 'au_loss_ramp_iters', 0)
            if iteration % 500 == 0 or iteration == warmup_iters + 1 or iteration == warmup_iters + ramp_iters:
                print(f"[AU Loss 调试] iter={iteration}, schedule={schedule}, weight={au_weight:.6f}, au_loss={au_loss.item():.6f}, weighted_au_loss={au_weight * au_loss.item():.6f}")
                if au_extractor_type == "opengraphau" and au_select_indices and len(au_select_indices) < 41:
                    from utils.opengraphau_extractor import OPENGRAHPAU_AU_NAMES
                    print(f"[AU Loss 调试] 比较的 AU: {[OPENGRAHPAU_AU_NAMES[i] for i in au_select_indices]}")
        # ===== 0117AU loss =====

        # ===== 1.26新添加修改 注意力约束 Loss =====
        attn_constraint_loss = None
        if stage == "fine" and getattr(full_args, 'use_attention_constraint', False):
            # 获取 deformation 网络对象
            deform_net = gaussians._deformation.deformation_net

            # 确保统计值已计算（在 attention_query_audio_batch 中计算并存储）
            if (getattr(deform_net.args, 'sz_loss_mode', 'legacy') == 'legacy'
                    and hasattr(deform_net, 'audio_attn_upper')):
                # 提取各区域统计值
                audio_attn_upper = deform_net.audio_attn_upper
                au_attn_upper = deform_net.au_attn_upper
                audio_attn_mouth = deform_net.audio_attn_mouth
                au_attn_mouth = deform_net.au_attn_mouth

                # 获取超参
                margin = getattr(full_args, 'attn_constraint_margin', 0.05)
                w_attn = getattr(full_args, 'attn_constraint_weight', 0.001)
                warmup_iters = getattr(full_args, 'attn_constraint_warmup_iters', 2000)

                # 计算 Warm-up 权重
                if iteration < warmup_iters:
                    w_attn_actual = w_attn * (iteration / warmup_iters)
                else:
                    w_attn_actual = w_attn

                # Hinge Loss 设计：
                # 上半脸：希望 AU > 音频 + margin
                L_upper = F.relu(audio_attn_upper - au_attn_upper + margin)
                # 嘴部：希望音频 > AU + margin
                L_mouth = F.relu(au_attn_mouth - audio_attn_mouth + margin)

                attn_constraint_loss = L_upper + L_mouth
                loss = loss + w_attn_actual * attn_constraint_loss
            elif getattr(deform_net.args, 'sz_loss_mode', 'legacy') == 'per_frame':
                from utils.sz_pab import raar_loss
                sz_stats = deform_net.sz_context
                if sz_stats is None:
                    raise RuntimeError('RAAR requires canonical regional attention statistics')
                attn_constraint_loss = raar_loss(sz_stats, margin=getattr(full_args, 'attn_constraint_margin', 0.05))
                loss = loss + getattr(full_args, 'attn_constraint_weight', 0.001) * attn_constraint_loss
        # ===== 1.26新添加结束 注意力约束 Loss =====

        if opt.lip_fine_tuning:
            lip_l1_loss = l1_loss(output["rendered_lips_tensor"],output["gt_lips_tensor"])*0.4
            loss+=lip_l1_loss
        if opt.depth_fine_tuning:
            generated_mask = torch.sigmoid(output["depth_tensor"])*2-1
            depth_loss = l1_loss(output["gt_masks_tensor"],generated_mask)*0.4
            loss += depth_loss

        # ===== 3.15新添加同步损失（SyncNet，仅 fine 阶段） =====
        sync_loss = None
        if stage == "fine" and syncnet is not None and wav_path_sync:
            from utils.sync_loss import compute_sync_loss, get_sync_loss_weight
            sync_loss = compute_sync_loss(
                image_tensor, viewpoint_cams, wav_path_sync, syncnet, device
            )
            if sync_loss is not None:
                fine_start_iter = 0  # fine 阶段内从 0 开始
                w_sync = get_sync_loss_weight(iteration, fine_start_iter, full_args)
                if w_sync > 0:
                    loss = loss + w_sync * sync_loss

        # 反向传播
        loss.backward()
        if torch.isnan(loss).any():
            print("loss is nan,end training, reexecv program now.")
            os.execv(sys.executable, [sys.executable] + sys.argv)
        viewspace_point_tensor_grad = torch.zeros_like(viewspace_point_tensor)
        for idx in range(0, len(viewspace_point_tensor_list)):
            viewspace_point_tensor_grad = viewspace_point_tensor_grad + viewspace_point_tensor_list[idx].grad
        iter_end.record()


        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_psnr_for_log = 0.4 * psnr_ + 0.6 * ema_psnr_for_log
            total_point = gaussians._xyz.shape[0]

            # wandb 记录
            if use_wandb:
                if iteration % 10 == 0:
                    log_dict = {"Ll1":Ll1.item()*0.8 , "psnr":psnr_, "perceptual_loss":perceptual_loss.item()*0.01, "ssim_loss":0.2*(1-ssim_loss.item()), "loss":loss.item(), 'total_point': total_point}
                    if au_loss is not None:
                        log_dict["au_loss"] = au_loss.item()
                    #1.26新添加修改
                    if attn_constraint_loss is not None:
                        log_dict["attn_loss"] = attn_constraint_loss.item()
                    #3.15新添加
                    if sync_loss is not None:
                        log_dict["sync_loss"] = sync_loss.item()
                    #1.26新添加修改结束
                    for i, params in enumerate(opt.train_l):
                        log_dict[f'{params}_lr'] = torch.tensor(gaussians.optimizer.param_groups[i]['lr'])
                    if opt.lip_fine_tuning:
                        log_dict["lip_l1_loss"] = lip_l1_loss.item()
                    if opt.depth_fine_tuning:
                        log_dict["depth_loss"] = depth_loss.item()
                    wandb.log(log_dict)

            # tqdm 进度条上展示 EMA loss / PSNR / 点数
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                          "psnr": f"{psnr_:.{2}f}",
                                          "point":f"{total_point}"})
                progress_bar.update(10)

                # 1.26新添加：每 100 iter 打印一次区域注意力统计，观察约束效果
                if stage == "fine" and iteration % 100 == 0 and getattr(full_args, 'use_attention_constraint', False):
                    deform_net = gaussians._deformation.deformation_net
                    if hasattr(deform_net, 'audio_attn_upper'):
                        print(f"\n[约束统计 ITER {iteration}]")
                        print(f"  上半脸: 音频={deform_net.audio_attn_upper:.4f}, AU组={deform_net.au_attn_upper:.4f}")
                        print(f"  嘴部区域: 音频={deform_net.audio_attn_mouth:.4f}, AU组={deform_net.au_attn_mouth:.4f}")
                        if attn_constraint_loss is not None:
                            print(f"  约束 Loss: {attn_constraint_loss.item():.6f}")
                #1.26新添加结束
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            timer.pause()
            # 定期保存当前渲染图和 GT，用于可视化
            #3.5新添加：改为1000iter
            if iteration % 1000 == 0 or iteration == 1:
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration, stage, torch.cat([gt_image_tensor, image_tensor]), viewpoint_cams[0].uid)

            timer.start()
            # -------------------------
            # Densification & Pruning：根据梯度与不透明度，增加/删除高斯点
            # -------------------------
            if iteration < opt.densify_until_iter:
                if stage == "coarse" or (stage=="fine"and opt.split_gs_in_fine_stage):
                    # Keep track of max radii in image-space for pruning
                    gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                    gaussians.add_densification_stats(viewspace_point_tensor_grad, visibility_filter)

                    if stage == "coarse":
                        opacity_threshold = opt.opacity_threshold_coarse
                        densify_threshold = opt.densify_grad_threshold_coarse
                    else:
                        opacity_threshold = opt.opacity_threshold_fine_init - iteration*(opt.opacity_threshold_fine_init - opt.opacity_threshold_fine_after)/(opt.densify_until_iter)
                        densify_threshold = opt.densify_grad_threshold_fine_init - iteration*(opt.densify_grad_threshold_fine_init - opt.densify_grad_threshold_after)/(opt.densify_until_iter )
                    if  iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 and gaussians.get_xyz.shape[0]<50000:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None

                        gaussians.densify(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold, 5, 5, scene.model_path, iteration, stage)
                    if  iteration > opt.pruning_from_iter and iteration % opt.pruning_interval == 0:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        # print("pruning")
                        # print(f"densify_threshold:{densify_threshold}, opacity_threshold:{opacity_threshold}, size_threshold:{size_threshold}")
                        gaussians.prune(densify_threshold, opacity_threshold, scene.cameras_extent, size_threshold)

                    # if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0 :
                    if iteration % opt.densification_interval == 0 and gaussians.get_xyz.shape[0]<50000 and opt.add_point:
                        gaussians.grow(5,5,scene.model_path,iteration,stage)
                        # torch.cuda.empty_cache()
                    # if stage == 'fine' and iteration % opt.opacity_reset_interval == 0:
                    #     print("reset opacity")
                    #     gaussians.reset_opacity()


            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")


def training(dataset, hyper, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, expname, use_wandb, full_args=None):
    """
    上层封装：创建 Scene / GaussianModel，先跑 coarse 阶段再跑 fine 阶段。
    """
    # first_iter = 0
    tb_writer = prepare_output_and_logger(expname)
    if use_wandb:
        wandb.init(project="TalkingGaussians", name=expname)

    # 构建高斯模型（包含 SH 系数、位置、缩放、旋转等可学习参数）
    # 1.26新添加：使用 full_args 让 deformation_net 也能读取自定义开关（如 use_attention_constraint）
    gaussians = GaussianModel(dataset.sh_degree, full_args or hyper)
    dataset.model_path = args.model_path
    timer = Timer()
    # Scene：负责加载数据、相机、驱动渲染等
    scene = Scene(dataset, gaussians, load_coarse=None, full_args=full_args)
    timer.start()

   #3.5新添加
    if checkpoint:
        # 断点续训：只运行 fine 阶段，跳过 coarse（checkpoint 通常来自 fine 阶段中断）
        print("\n[断点续训] 检测到 --start_checkpoint，跳过 coarse 阶段，仅运行 fine 阶段")
        scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                             checkpoint_iterations, checkpoint, debug_from,
                             gaussians, scene, "fine", tb_writer, opt.iterations, timer, use_wandb,
                             full_args=full_args)
    #3.5新添加结束
    else:
        # 正常训练：先 coarse 再 fine
        train_l_temp = opt.train_l
        opt.train_l = ["xyz", "deformation", "grid", "f_dc", "f_rest", "opacity", "scaling", "rotation"]
        print(opt.train_l)
        scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                             checkpoint_iterations, checkpoint, debug_from,
                             gaussians, scene, "coarse", tb_writer, opt.coarse_iterations, timer, use_wandb,
                             full_args=full_args)

        # fine 阶段恢复原始的可训练参数配置
        opt.train_l = train_l_temp
        print(opt.train_l)
    # 打印 fine 阶段 AU loss 权重调度策略（AU loss 只在 fine 阶段生效）
    if full_args is not None and getattr(full_args, "use_au_loss", False):
        schedule = getattr(full_args, 'au_loss_schedule', 'constant')
        target_weight = getattr(full_args, 'au_loss_weight', 0.1)
        min_weight = getattr(full_args, 'au_loss_min_weight', 0.0)
        warmup_iters = getattr(full_args, 'au_loss_warmup_iters', 0)
        ramp_iters = getattr(full_args, 'au_loss_ramp_iters', 0)
        print("\n" + "="*80)
        print("[Fine 阶段] AU Loss 权重调度策略")
        print("="*80)
        print(f"  策略: {schedule}")
        print(f"  目标权重: {target_weight}")
        if schedule != "constant":
            print(f"  最小权重: {min_weight}")
            print(f"  warmup 迭代数: {warmup_iters} (iter 1~{warmup_iters})")
            print(f"  ramp 迭代数: {ramp_iters} (iter {warmup_iters+1}~{warmup_iters+ramp_iters})")
            print(f"  权重变化曲线:")
            print(f"    iter 1~{warmup_iters}: weight = {min_weight}")
            print(f"    iter {warmup_iters+1}~{warmup_iters+ramp_iters}: weight = {min_weight} → {target_weight} ({schedule})")
            print(f"    iter {warmup_iters+ramp_iters+1}+: weight = {target_weight}")
        print("="*80 + "\n")
    # 3.9新添加：无 checkpoint 时才执行 fine 阶段（有 checkpoint 时已在上面 813-819 行执行过）
    if not checkpoint:
        scene_reconstruction(dataset, opt, hyper, pipe, testing_iterations, saving_iterations,
                             checkpoint_iterations, checkpoint, debug_from,
                             gaussians, scene, "fine", tb_writer, opt.iterations, timer, use_wandb,
                             full_args=full_args)

def prepare_output_and_logger(expname):
    """
    创建输出目录 ./output/<expname>，保存配置，并初始化 TensorBoard writer。
    """
    if not args.model_path:
        # if os.getenv('OAR_JOB_ID'):
        #     unique_str=os.getenv('OAR_JOB_ID')
        # else:
        #     unique_str = str(uuid.uuid4())
        unique_str = expname

        args.model_path = os.path.join("./output/", unique_str)
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, stage, dataset_type):
    """
    在指定的 testing_iterations 上进行评估：
    - 渲染若干 test/train 视角，计算 L1 / PSNR 等指标并写入 TensorBoard；
    - 同时记录 opacity / motion 等直方图信息。
    """
    if tb_writer:
        tb_writer.add_scalar(f'{stage}/train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar(f'{stage}/train_loss_patchestotal_loss', loss.item(), iteration)
        tb_writer.add_scalar(f'{stage}/iter_time', elapsed, iteration)


    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        #
        validation_configs = ({'name': 'test', 'cameras' : [scene.getTestCameras()[idx % len(scene.getTestCameras())] for idx in range(10, 5000, 299)]},
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(10, 5000, 299)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians,stage=stage, cam_type=dataset_type, *renderArgs)["render"], 0.0, 1.0)
                    if dataset_type == "PanopticSports":
                        gt_image = torch.clamp(viewpoint["image"].to("cuda"), 0.0, 1.0)
                    else:
                        gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    try:
                        if tb_writer and (idx < 5):
                            tb_writer.add_images(stage + "/"+config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                            if iteration == testing_iterations[0]:
                                tb_writer.add_images(stage + "/"+config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    except:
                        pass
                    l1_test += l1_loss(image, gt_image).mean().double()
                    mask=None

                    psnr_test += psnr(image, gt_image, mask=mask).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                # print("sh feature",scene.gaussians.get_features.shape)
                if tb_writer:
                    tb_writer.add_scalar(stage + "/"+config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(stage+"/"+config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram(f"{stage}/scene/opacity_histogram", scene.gaussians.get_opacity, iteration)

            tb_writer.add_scalar(f'{stage}/total_points', scene.gaussians.get_xyz.shape[0], iteration)
            tb_writer.add_scalar(f'{stage}/deformation_rate', scene.gaussians._deformation_table.sum()/scene.gaussians.get_xyz.shape[0], iteration)
            tb_writer.add_histogram(f"{stage}/scene/motion_histogram", scene.gaussians._deformation_accum.mean(dim=-1)/100, iteration,max_bins=500)

        torch.cuda.empty_cache()

def evaluate_video(video_dir, GT_video_dir, short_configs='Obama2'):
    os.system(f"python eval/compare_video.py --video_dir {video_dir} --GT_video_dir {GT_video_dir} --store_result --short_configs {short_configs} --face_crop ")

def setup_seed(seed):
    """为了复现性：固定 torch / numpy / random 的随机种子，并设置 cudnn 为确定性。"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
if __name__ == "__main__":
    # Set up command line argument parser
    # torch.set_default_tensor_type('torch.FloatTensor')
    torch.cuda.empty_cache()
    parser = ArgumentParser(description="Training script parameters")
    setup_seed(6666)
    # 从 arguments.py 中注册模型/优化/渲染相关的参数组
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[500*i for i in range(100)])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1000, 3000, 4000, 5000, 6000, 7_000, 9000, 10000, 12000, 14000, 20000, 30_000, 45000, 60000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--expname", type=str, default = "")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--configs", type=str, default = "")
    # 0117AU loss（避免与 ParamGroup 中的参数重复）
    parser.add_argument("--use_au_loss", action="store_true", help="是否使用 AU loss")
    parser.add_argument("--au_loss_weight", type=float, default=0.1, help="AU loss 权重")
    parser.add_argument("--au_loss_schedule", type=str, default="constant",
                        choices=["constant", "linear", "cosine"],
                        help="AU loss 权重调度方式")
    parser.add_argument("--au_loss_min_weight", type=float, default=0.0,
                        help="AU loss 最小权重（warmup/起始值）")
    parser.add_argument("--au_loss_warmup_iters", type=int, default=0,
                        help="AU loss 前期保持最小权重的迭代数")
    parser.add_argument("--au_loss_ramp_iters", type=int, default=0,
                        help="AU loss 权重线性/余弦上升的迭代数（0 表示直接到目标权重）")
    # OpenGraphAU 相关参数
    parser.add_argument(
        "--au_extractor_type",
        type=str,
        default="me_graphau",
        choices=["me_graphau", "opengraphau", "jaanet"],
        help="AU 提取器类型：'me_graphau'（12 个 AU）、'opengraphau'（41 个 AU）或 'jaanet'（12/8 个 AU）"
    )
    parser.add_argument(
        "--au_select_indices",
        type=str,
        default="",
        help="要比较的 AU 索引（逗号分隔，0-40），例如 '0,1,2,9,11' 表示 AU1,AU2,AU4,AU12,AU14。如果为空，则比较所有 41 个 AU（仅 OpenGraphAU 使用）"
    )
    # JAANet 相关参数
    parser.add_argument(
        "--jaanet_dataset",
        type=str,
        default="DISFA",
        choices=["BP4D", "DISFA", "bp4d", "disfa"],
        help="JAANet 训练所用的数据集（决定 AU 种类与数量），当前支持 BP4D（12 AU）或 DISFA（8 AU）",
    )
    parser.add_argument(
        "--jaanet_version",
        type=str,
        default="v1",
        choices=["v1", "v2", "V1", "V2"],
        help="JAANet 版本：v1（ECCV）或 v2（IJCV）",
    )
    parser.add_argument(
        "--jaanet_epoch",
        type=int,
        default=-1,
        help="若 JAANet 权重文件命名为 *_<epoch>.pth，在此指定 epoch；若为负数则使用不带 epoch 的权重文件",
    )
    parser.add_argument(
        "--jaanet_checkpoints_dir",
        type=str,
        default=os.path.join("PyTorch-JAANet", "checkpoints"),
        help="JAANet 子模块权重所在目录，默认 PyTorch-JAANet/checkpoints",
    )
    # 1.26新添加 注意力约束参数
    parser.add_argument("--attn_constraint_warmup_iters", type=int, default=2000, help="注意力约束 warm-up 的迭代次数")
    # 3.15新添加同步损失（SyncNet，复用 eval 脚本环境）
    parser.add_argument("--use_sync_loss", action="store_true", help="是否使用 SyncNet 同步损失（仅 fine 阶段）")
    parser.add_argument("--sync_loss_weight", type=float, default=0.01, help="同步损失权重")
    parser.add_argument("--sync_loss_warmup_iters", type=int, default=2000, help="同步损失 warm-up 迭代数")
    parser.add_argument("--syncnet_model_path", type=str, default=None, help="SyncNet 模型路径（默认用 syncnet_python/data/syncnet_v2.model）")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    # 若传入 configs（mmcv 格式配置文件），则与命令行参数合并
    if args.configs:
        import mmcv
        from utils.params_utils import merge_hparams
        config = mmcv.Config.fromfile(args.configs)
        args = merge_hparams(args, config)
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), hp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.expname, args.use_wandb, full_args=args)

    # All done
    print("\nTraining complete.")
