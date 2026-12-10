# 创新点一 SZ-PAB 本地代码补全总结

日期：2026-12-10

## 已完成

- 新增 `utils/sz_pab.py`：canonical 区域定义/投影分类、区域注意力偏置、区域统计和 RAAR hinge loss。
- 在 Transformer 的 scaled dot-product attention 前加入可选 bias，并逐层透传区域 ID；默认关闭时旧 attention 计算保持原样。
- 在 deformation batch 路径加入区域模式分流与统计上下文。legacy 模式保留原统计；per-frame 模式停用旧统计，避免重复计算。
- 训练入口加入 per-frame RAAR 分支，renderer 输出新增 `sz` 统计。
- 注册 SZ-PAB、约束参数和验证数据路径；`merge_hparams()` 支持 TrainingParams，对未注册训练配置项报错。
- 新增 `arguments/sz_pab_64_dim_1.py`，固化方案中的网络、权重、JAANet、五项 AU 输入和 long_new 路径。
- 移除训练入口中重复注册的注意力约束参数，避免 argparse 冲突。

## 检查结果

- `python3 -m py_compile` 覆盖本次 Python 改动文件，通过。
- 数值检查未运行：当前 `python3` 环境未安装 PyTorch（`ModuleNotFoundError: No module named 'torch'`）。需在项目训练环境按执行方案 §11.2 重跑核心数值验证。

## 尚需完成（训练前阻断项）

1. **需要在训练环境检查生成的参考区域图。** 区域定义现从训练集第 0 帧对应关键点、head mask 和相机建立，并随 checkpoint 存取；仍应把区域叠图导出或可视化，确认嘴部/上脸 ROI 对齐后再做正式训练。
2. **配置合并需在项目环境确认。** 检查 `mmcv.Config.fromfile` 能否正确读取这些配置字典、TrainingParams 字段均已注册，以及验证路径字段名能正常经过 argparse。
4. 配置启用 JAANet AU loss。确认权重文件存在且五个 AU 激活帧输入非 None，再启动训练。
5. 尚未实现方案 §10 的 ROI/注意力可视化修正和首个 fine batch 诊断日志。
6. 未运行 long_new 数据划分审查、C0-C3 训练对照、反馈脚本及实际画质/AU/同步评估；需要数据、GPU 和训练环境。

在训练环境完成配置加载检查、参考区域图目视确认和 PyTorch 数值测试前，请勿启动正式训练。仓库存在其他未提交改动，推送时仅暂存本次文件，避免夹带其他实验文件、权重或日志。

## 修改文件

`arguments/__init__.py`、`arguments/sz_pab_64_dim_1.py`、`utils/params_utils.py`、`utils/sz_pab.py`、`scene/transformer/scale_dot_product_attention.py`、`scene/transformer/multi_head_attention.py`、`scene/transformer/transformer.py`、`scene/deformation.py`、`scene/__init__.py`、`scene/gaussian_model.py`、`gaussian_renderer/__init__.py`、`train.py`。

## GitHub 更新命令

从仓库根目录执行。先核对分支和远端，然后只暂存列出的文件，不要使用 `git add .`：

```bash
git status --short
git branch --show-current
git remote -v

git add GaussianTalker_AU_loss--_att_constraint/arguments/__init__.py \
  GaussianTalker_AU_loss--_att_constraint/arguments/sz_pab_64_dim_1.py \
  GaussianTalker_AU_loss--_att_constraint/utils/params_utils.py \
  GaussianTalker_AU_loss--_att_constraint/utils/sz_pab.py \
  GaussianTalker_AU_loss--_att_constraint/scene/transformer/scale_dot_product_attention.py \
  GaussianTalker_AU_loss--_att_constraint/scene/transformer/multi_head_attention.py \
  GaussianTalker_AU_loss--_att_constraint/scene/transformer/transformer.py \
  GaussianTalker_AU_loss--_att_constraint/scene/deformation.py \
  GaussianTalker_AU_loss--_att_constraint/scene/__init__.py \
  GaussianTalker_AU_loss--_att_constraint/scene/gaussian_model.py \
  GaussianTalker_AU_loss--_att_constraint/gaussian_renderer/__init__.py \
  GaussianTalker_AU_loss--_att_constraint/train.py \
  GaussianTalker_AU_loss--_att_constraint/docs/创新点一_SZ-PAB_本地代码补全总结.md

git diff --cached --check
git diff --cached --stat
git commit -m "Implement SZ-PAB regional attention control"
git push -u origin HEAD
```

若目标远端不叫 `origin`，按 `git remote -v` 输出替换。提交前检查暂存区，只包含以上文件。
