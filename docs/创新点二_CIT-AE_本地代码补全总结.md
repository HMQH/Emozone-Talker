# 创新点二 CIT-AE 本地代码补全总结

日期：2026-12-10

## 已完成的改动

- 新增 `utils/au_temporal_windows.py`：AU bank 打包、clip manifest 校验、按真实帧 ID 构造 `[T,5]` 窗口、边界复制 padding、窗口来源索引和统计摘要。
- 新增 `scene/au_temporal.py`：`TemporalAUEncoder`，实现方案要求的 `main_scalar`：五通道 `Conv1d(groups=5)`、中心标量、共享 MLP、5 槽 token adapter；同时支持 `mean` 和 `filter` 消融模式。
- 在参数组中注册 `au_temporal_mode`、`au_window_size`、共享编码器维度和 clip manifest 参数。
- 在 `CameraInfo -> Camera -> renderer` 链路中透传 `au_window` 和 `au_source_frame_id`。
- reader 在非 legacy 模式下从完整五维 AU bank 生成窗口，按 `img_id` 与 clip 边界对齐；训练集、验证集分别构窗，不依赖随机 batch 顺序。
- renderer 在 CIT-AE 模式下向五路 AU 输入传递 `[B,T,1]`，legacy 模式保留原逐帧 `[B,1]` 输入。
- deformation batch 路径接入 `legacy/mean/filter/shared`：shared 模式执行完整 CIT-AE，其他模式用于对照；旧非 batch 路径在非 legacy 模式下显式报错，避免误用逐帧输入。
- 新增 `arguments/cit_ae_64_dim_1.py`，固定 `shared`、窗口 8、hidden 128、shared dim 64，并继承现有 SZ-PAB 配置。
- checkpoint 保存 `au_temporal_config.json`，记录架构、模式、窗口、中心位置、padding、通道顺序、token 布局和 AU 单位；新增时序模块参数进入 `deformation.pth`。
- checkpoint 加载兼容检查允许完整缺失旧版本的 CIT-AE 参数，但拒绝部分缺失、未知键和结构不匹配。
- 新增 `scripts/check_cit_ae_regression.py`：比较 Control5 AU MAE、AU-Jerk、Worst-10% Sync、Avg Windowed Sync 及画质指标，输出 `feedback.json`/`feedback.md`。

## 静态检查结果

- 本次涉及 Python 文件已执行 `python3 -m py_compile`，通过。
- 合成窗口数值测试未运行：当前 shell 缺少 `numpy`；此前环境也缺少 `torch`。必须在项目训练环境执行方案中的窗口、中心对齐、通道独立性、shared 梯度和保存恢复测试。

## 还需要完成

1. 在训练环境确认 `clip_boundaries.json` 存在、`total_frames` 与 AU bank 长度一致，且 start/end 与 `img_id` 编号一致。当前配置默认使用：
   `/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new/clip_boundaries.json`。
2. 检查 `transforms_train.json` 与 `transforms_val.json` 的真实帧 ID 不重叠，并确认验证集不是稀疏采样导致大量 singleton window；若上下文不足，记录 `INSUFFICIENT_CONTEXT`，不要把结果当成有效时序验证。
3. 在有 PyTorch 的环境运行方案 §11.2 的最小验证，并检查真实 fine batch 的五路输入形状为 `[B,8,1]`、中心索引为 4、`au_temporal`/shared/token adapter 有梯度。
4. 核对 JAANet/CSV 的 AU 单位为 `[0,1]`，五列顺序为 AU1/AU2/AU4/AU6/AU9；不能把 OpenFace 0–5 与 JAANet 0–1 混合。
5. 用同一数据、种子、预算和 SZ-PAB 版本跑 T0 legacy、T1 mean、T2 filter、T3 shared；只把 T3 称为本方案完整 `main_scalar`，不能只凭 AU-Jerk 下降判断成功。
6. 完成长序列连续验证片段评估：Avg Windowed Sync、Worst-10% Sync、Control5 AU MAE、clip-aware AU-Jerk、PSNR/LPIPS/LSE-D，再调用新增反馈脚本。当前仓库未自动启动训练或真实评估。

## 重要运行限制

`au_window_size=8` 使用目标帧前 4 帧到后 3 帧，属于带 lookahead 的离线窗口。训练和推理必须使用相同窗口规则；它不能直接宣称为零延迟在线推理。

本地工作区已有大量其他未提交改动。本次提交时只能暂存下面列出的 CIT-AE 文件，避免把日志、权重、删除文件或其他实验改动一并推送。

## GitHub 更新命令

在项目仓库根目录 `/data/CTT/GaussianTalker_AU_loss--_att_constraint` 执行：

```bash
cd /data/CTT/GaussianTalker_AU_loss--_att_constraint
git status --short
git branch --show-current
git remote -v

git add arguments/__init__.py \
  arguments/cit_ae_64_dim_1.py \
  utils/au_temporal_windows.py \
  scene/au_temporal.py \
  scene/talking_dataset_readers.py \
  scene/cameras.py \
  scene/dataset.py \
  scene/deformation.py \
  scene/gaussian_model.py \
  scene/__init__.py \
  gaussian_renderer/__init__.py \
  scripts/check_cit_ae_regression.py \
  docs/创新点二_CIT-AE_本地代码补全总结.md

git diff --cached --check
git diff --cached --stat
git commit -m "Implement CIT-AE temporal AU encoder"
git push -u origin HEAD
```

如果远端名称不是 `origin`，按 `git remote -v` 的实际名称替换。提交前确认暂存区只包含上述文件。
