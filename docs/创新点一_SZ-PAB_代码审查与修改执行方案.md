# 创新点一 SZ-PAB：服务器代码修改执行方案 v2.4（训练与验证统一使用 long_new）

依据：`E:/2026ACM_MM/备份` 中的服务器代码快照，以及论文 §3.2、式 (7)–(10)。更新日期：2026-12-10。

**执行前提：直接使用服务器现有环境、数据、训练器和启动命令。本方案只修改创新点一：固定区域、注意力偏置 B、区域注意力正则 RAAR，以及它们必需的配置/保存/诊断接线。** 本文仅提供服务器修改说明；文中的代码由用户在服务器创建或修改，本地备份代码保持原状。

v2.1 已按用户提供的实际 W028 训练命令，写明服务器固定配置 `arguments/sz_pab_64_dim_1.py` 的完整内容。注意力约束沿用 `attn_constraint_weight=0.001`、`attn_constraint_margin=0.05`；AU loss 沿用 `au_loss_weight=0.1`，不使用此前方案的 `lambda_raar=0.01/raar_margin=0.1`。这里保留原实验超参数，用于比较 SZ-PAB 代码修改本身。

**v2.2 的执行顺序以 §12 为准：先保留完整原版与原算法分支，再逐项启用、评估、生成反馈；出现退化时保留原模型并按报告回退。** 新 B 改为零初始化。§6 原先“删除旧统计块”和 §8 原先“直接替换旧 loss”的做法已改为保留双分支，不能绕过 §12 一次性改掉基线。§13 提供服务器反馈脚本的完整代码，只写在本文，不创建或修改本地代码文件。

**v2.3 指定训练集和验证集都使用 `/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new`：训练读取其中的 `transforms_train.json`，验证读取其中的 `transforms_val.json`。** 原来的 MEAD_W028 只作为已有基线实验保留，不再作为新方案的训练集。服务器 agent 不需要额外拼接外部验证目录；必须确认训练与验证都从同一个 long_new 根目录读取，自动参数选择若后续启用也只用该目录的验证划分。

## 1. 新版纠正了什么

| 旧文档的不妥处 | 新版处理 |
|---|---|
| 用本地开源推理目录推断服务器缺环境、数据和训练器 | 全部删除这些前置要求。服务器直接使用现有训练链路 |
| 将“本地未找到 RAAR 消费端”写成完整训练缺失结论 | 仅确认备份中的统计代码和 `utils/loss_utils.py` 没有 RAAR 实现；服务器训练器按下面的锚点接入/替换，避免重复加 loss |
| 没发现服务器配置中的五 AU 默认关闭问题 | 补充必须启用的五个 AU 配置及实际 batch 检查 |
| 建议保存每点 region_ids、增密后维护标签，步骤偏重且容易错序 | 每次 fine forward 用固定 canonical 分区重新判定当前 canonical xyz；不保存每点标签、不修改增密/剪枝函数 |
| 分区只有接口设想，缺少可直接落地的实现 | 提供完整区域构造、投影分类、保存/加载代码 |
| 要求改写旧单样本分支、修全部通用问题 | 本次限定正在使用的 9-token batch 路径；不改 CIT-AE、数据预处理、通用训练/渲染流程 |
| 消融默认把原有 RAAR 也关掉，未必符合服务器实际 | 先记录服务器现有设置；主比较为现有训练方案与补全方案。B/RAAR 四组合仅作为后续模块分析 |

确认仍成立的核心事实：备份中的 `scene/deformation.py`、三个 Transformer 文件和 `gaussian_renderer/__init__.py` 与先前公开版本逐字节相同，实际 attention 没有区域加性偏置 B。`utils/mask_utils.py` 仍按点云 min/max 比例判区，不是关键点固定分区。

**不再执行旧文档的环境准备、权重下载、等待训练器、全项目清理等步骤。**

## 2. 本次要改哪些文件

路径均相对服务器项目根目录；行号对应备份快照，以函数名/原语句为修改锚点。

| 文件 | 必改位置 | 修改内容 |
|---|---|---|
| `utils/sz_pab.py`（新增） | 本文 §4 的完整代码 | 固定区域、每头区域 B、区域统计、RAAR |
| `arguments/__init__.py` | `ModelHiddenParams`、`OptimizationParams` | 注册模块开关，统一已有约束参数的注册位置 |
| `utils/params_utils.py` | `merge_hparams()` | 增加 TrainingParams 配置组，固定原 train.py 的训练选项 |
| `arguments/sz_pab_64_dim_1.py`（服务器待新增） | 本文 §3 | 固定用户实际命令中的开关、权重、JAANet、checkpoint 设置 |
| `scene/transformer/scale_dot_product_attention.py:24` | `ScaleDotProductAttention.forward()` | softmax 前加 B |
| `scene/transformer/multi_head_attention.py:22` | `MultiHeadAttention.forward()` | 透传 B |
| `scene/transformer/transformer.py:21,46` | 两个 forward、Layer 构造器 | 注册可学习 B；透传 region_ids |
| `scene/deformation.py:201` | `attention_query_audio_batch()` | 固定区域分类、传入 transformer、返回本次区域统计 |
| `scene/__init__.py:30` | `Scene.__init__()` 末尾、`Scene.save()` | 一次初始化分区；每个 checkpoint 保存分区定义 |
| `gaussian_renderer/__init__.py:358` | fine 输出字典 | 返回区域统计给训练器；区域图使用相同分区 |
| 服务器现有训练入口 | `loss.backward()` 前、fine 分支 | 接入 RAAR；已有同类损失时替换，不能重复叠加 |
| `scene/gaussian_model.py:248` | `load_model()` | 只在加载旧权重时允许新 bias 缺键 |

不需要修改 `prune_points()`、`densification_postfix()` 或 AU 编码器。本方案中分类使用当前点坐标、固定区域边界，因此点数变化自动适配。

batch token 顺序固定为：`audio=0, blink/AU45=1, AU1=2, AU2=3, AU4=4, AU6=5, AU9=6, camera=7, null=8`。RAAR 的表情 AU 概率取 `2:7` 求和；AU45 单独保留。

## 3. 第一步：参数与五 AU 输入先接通

### 3.1 注册参数

在 `arguments/__init__.py::ModelHiddenParams.__init__()` 的 `super().__init__` **之前**加入：

```python
self.use_sz_pab = False
self.use_attention_constraint = False
self.sz_pab_init = 0.0
self.sz_region_mode = 'legacy'
self.sz_loss_mode = 'legacy'
```

在 `OptimizationParams.__init__()` 的 `super().__init__` 之前加入已有约束字段：

```python
self.attn_constraint_weight = 0.001
self.attn_constraint_margin = 0.05
```

在 `ModelParams.__init__()` 的 `super().__init__` 之前增加 `self.validation_source_path = ''`，用于记录和检查验证根目录；服务器已有同名参数时沿用原注册位置，避免重复注册。本轮其值与 source_path 相同，不需要外部加载器，见 §12.3。

用户的 train.py 已支持 `--use_attention_constraint`、`--attn_constraint_weight`、`--attn_constraint_margin`。如果这些字段原本通过 `train.py::parser.add_argument(...)` 注册，迁到上述参数组后删除原来的重复注册；如果已在相应参数组内，只修改默认值。**每个 CLI 名称只注册一次**，否则 argparse 会报 conflicting option string。原训练代码仍可读取 `args.attn_constraint_weight`，同时新代码可读取 `opt.attn_constraint_weight`。

`0.001` 与 `0.05` 来自用户现用命令；新增 B 从零初始化。`sz_region_mode` 可选 legacy/canonical，`sz_loss_mode` 可选 legacy/per_frame；旧配置保留 legacy/legacy 和关闭 B，新配置显式启用新方案。零初始化只保证初始 B 不改变注意力，不保证后续训练效果不变；AU loss 和注意力 loss 的权重是两个不同参数。

不能只向配置字典加键：`utils/params_utils.py::merge_hparams()` 会忽略未注册字段。训练器要将 `ModelHiddenParams.extract(args)` 传给 GaussianModel，`OptimizationParams.extract(args)` 传给 loss/optimizer；沿用现有提取流程即可。

### 3.2 合并固定训练选项

原 `utils/params_utils.py` 只读取四类参数，直接在配置里写额外 train.py 参数不会生效。在服务器将该函数替换为以下完整内容。TrainingParams 仍使用服务器 train.py 已有的注册项，不重复注册 AU/JAANet/checkpoint 的参数：

```python
def merge_hparams(args, config):
    groups = ['OptimizationParams', 'ModelHiddenParams', 'ModelParams',
              'PipelineParams', 'TrainingParams']
    for group in groups:
        for key, value in config.get(group, {}).items():
            if not hasattr(args, key):
                if group == 'TrainingParams':
                    raise ValueError('Unregistered training option: ' + key)
                continue
            setattr(args, key, value)
    return args
```

train.py 主入口的执行顺序必须是：**解析 CLI → 读取配置 → 调用上述 merge_hparams → extract 参数组 → 创建 AU 提取器/Scene/模型/optimizer**。不要在 extract 或创建 JAANet 后才合并，已有对象不会自动获得新设置。若原 train.py 用其他配置加载库，只需取得配置字典后在同一时机调用 merge_hparams，不必换库。

配置对同名 CLI 值有覆盖作用，与当前 merge_hparams 行为一致；本次只有配置固化的设置如此。后续做消融时改配置，不依赖在命令末尾追加相反开关。

### 3.3 在服务器新建固定配置

完成 §3.1 的参数组注册调整和 §3.2 的合并函数修改后，在服务器项目中新建 `arguments/sz_pab_64_dim_1.py`，完整内容如下：

```python
from pathlib import Path
import runpy

base = runpy.run_path(str(Path(__file__).with_name('64_dim_1_transformer.py')))
ModelHiddenParams = dict(base['ModelHiddenParams'])
OptimizationParams = dict(base['OptimizationParams'])
ModelParams = dict(base.get('ModelParams', {}))

ModelHiddenParams.update(
    use_sz_pab=True,
    use_attention_constraint=True,
    sz_pab_init=0.0,
    sz_region_mode='canonical',
    sz_loss_mode='per_frame',
    debug_attn=True,
)
OptimizationParams.update(
    attn_constraint_weight=0.001,
    attn_constraint_margin=0.05,
    lip_fine_tuning=True,
    depth_fine_tuning=True,
)
ModelParams.update(
    validation_source_path=(
        '/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new'
    ),
    use_au_au1=True,
    use_au_au2=True,
    use_au_au4=True,
    use_au_eye=True,
    use_au_nose=True,
)
TrainingParams = dict(
    use_au_loss=True,
    au_loss_weight=0.1,
    au_extractor_type='jaanet',
    jaanet_dataset='DISFA',
    jaanet_checkpoints_dir=(
        '/data/CTT/GaussianTalker_AU_loss--_att_constraint/'
        'PyTorch-JAANet/checkpoints'
    ),
    checkpoint_iterations=list(range(1000, 10001, 1000)),
)
```

这份服务器配置继承 `64_dim_1_transformer.py` 的网络、10,000 步训练及 coarse/fine 设定，并固定：

| 设置 | 固定值 |
|---|---|
| SZ-PAB / 区域约束 / 五个 AU | 全部开启 |
| AU loss | 开启，`au_loss_weight=0.1` |
| 注意力约束 | `attn_constraint_weight=0.001`、`attn_constraint_margin=0.05` |
| AU 提取器 | `jaanet`，`DISFA` |
| JAANet 权重 | `/data/CTT/GaussianTalker_AU_loss--_att_constraint/PyTorch-JAANet/checkpoints` |
| 嘴部 / 深度 fine tuning | 全部开启 |
| debug_attn | 开启，与用户原命令一致 |
| checkpoint_iterations | 1000、2000、…、10000 |
| 验证数据根目录 | `/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new` |
| 验证划分 | 该目录的 `transforms_val.json`，固定帧清单 |

训练/验证数据根目录固定为 long_new；输出目录、端口和日志文件保留在命令行。固定配置不会改变原 `arguments/64_dim_1_transformer.py`。

用现有训练入口确认 Scene 的 reader 实际收到这五个 True：调用链是 `Scene(..., full_args=...) -> readTalkingPortraitDatasetInfo(...,args=...) -> readCamerasFromTracksTransforms(...)`。在一个已知 AU 激活帧检查 Camera 的 `au_au1_f/au_au2_f/au_au4_f/au_eye_f/au_nose_f` 非 None，且送入 renderer 的对应张量与 CSV/已有预处理结果一致。**不能只看 token 存在：renderer 会把 None 替换成 0。**

## 4. 第二步：新增完整核心模块 `utils/sz_pab.py`

将下面整个代码块保存为该文件。它只使用服务器已有的 torch/numpy/opencv。

区域定义：`0=嘴部 ZA`、`1=上脸 ZE`、`2=过渡区 ZS`。以一张固定训练参考帧的关键点和相机建立 ROI，之后所有帧/点云都用同一 ROI 与投影矩阵；不会根据当前点云 min/max 重算边界。

```python
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CanonicalZones(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义随 checkpoint 旁的 sz_regions.pt 保存，避免旧 state_dict 加载冲突。
        self.register_buffer('projection', torch.eye(4), persistent=False)
        self.register_buffer('view', torch.eye(4), persistent=False)
        self.register_buffer('zone_map', torch.empty(0, 0, dtype=torch.uint8),
                             persistent=False)

    @property
    def ready(self):
        return self.zone_map.numel() > 0

    def load_definition(self, data):
        if int(data['version']) != 1:
            raise ValueError('Unsupported SZ region version')
        device = self.projection.device
        self.projection = data['projection'].detach().to(device).float()
        self.view = data['view'].detach().to(device).float()
        self.zone_map = data['zone_map'].detach().to(device).to(torch.uint8)
        if (self.projection.shape != (4, 4) or self.view.shape != (4, 4)
                or self.zone_map.ndim != 2 or not self.ready
                or (self.zone_map > 2).any()):
            raise ValueError('Invalid SZ region definition')
        self.frame_path = data.get('frame_path', '')

    def definition(self):
        if not self.ready:
            raise RuntimeError('SZ regions are not initialized')
        return dict(version=1, projection=self.projection.detach().cpu(),
                    view=self.view.detach().cpu(),
                    zone_map=self.zone_map.detach().cpu(),
                    frame_path=getattr(self, 'frame_path', ''))

    @torch.no_grad()
    def forward(self, xyz):
        if not self.ready:
            raise RuntimeError('Initialize canonical regions before fine forward')
        if xyz.ndim == 3:
            xyz = xyz[0]  # 当前实现同身份、共享 canonical 点云。
        xyz = xyz[:, :3].detach().float()
        h, w = self.zone_map.shape
        hom = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1)
        clip = hom @ self.projection
        view = hom @ self.view
        ndc = clip[:, :2] / (clip[:, 3:4] + 1e-7)
        pixel = torch.stack((((ndc[:, 0] + 1) * w - 1) * 0.5,
                             ((ndc[:, 1] + 1) * h - 1) * 0.5), -1)
        valid = (torch.isfinite(pixel).all(-1) & (clip[:, 3] > 1e-6)
                 & (view[:, 2] > 0.2)
                 & (pixel[:, 0] >= 0) & (pixel[:, 0] <= w - 1)
                 & (pixel[:, 1] >= 0) & (pixel[:, 1] <= h - 1))
        ids = torch.full((xyz.shape[0],), 2, dtype=torch.long, device=xyz.device)
        xy = pixel[valid].round().long()
        ids[valid] = self.zone_map[xy[:, 1], xy[:, 0]].long()
        return ids


def build_zone_definition(camera, landmarks_xy, frame_path=''):
    """landmarks_xy: 当前 camera 分辨率下的 68 个 (x,y) 点。"""
    lms = np.asarray(landmarks_xy, dtype=np.float32)
    if lms.shape != (68, 2) or not np.isfinite(lms).all():
        raise ValueError('Expected 68 finite (x,y) landmarks')
    h, w = camera.image_height, camera.image_width
    head = np.asarray(camera.head_mask, dtype=bool)
    if head.shape != (h, w):
        raise ValueError('Canonical head mask resolution mismatch')
    face_width = float(lms[:, 0].max() - lms[:, 0].min())
    if face_width <= 0:
        raise ValueError('Degenerate canonical landmarks')

    def roi(points, radius):
        mask = np.zeros((h, w), dtype=np.uint8)
        hull = cv2.convexHull(np.rint(points).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1)
        r = max(1, int(round(radius * face_width)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        return cv2.dilate(mask, kernel)

    mouth = roi(lms[48:60], 0.02).astype(bool) & head
    # 眉、眼、鼻；补充眼外侧下方的脸颊锚点以覆盖 AU6。
    cheeks = np.stack(((lms[2] + lms[36]) / 2,
                       (lms[14] + lms[45]) / 2))
    upper = roi(np.concatenate((lms[17:48], cheeks), 0), 0.04).astype(bool)
    gap_r = max(1, int(round(0.01 * face_width)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2*gap_r+1, 2*gap_r+1))
    mouth_gap = cv2.dilate(mouth.astype(np.uint8), kernel).astype(bool)
    upper = upper & head & ~mouth_gap
    zone_map = np.full((h, w), 2, dtype=np.uint8)
    zone_map[upper] = 1
    zone_map[mouth] = 0
    if not mouth.any() or not upper.any():
        raise ValueError('Empty canonical mouth/upper ROI')
    return dict(version=1,
                projection=camera.full_proj_transform.detach().cpu().float(),
                view=camera.world_view_transform.detach().cpu().float(),
                zone_map=torch.from_numpy(zone_map), frame_path=str(frame_path))


class RegionAttentionBias(nn.Module):
    def __init__(self, n_head, init_strength=0.0):
        super().__init__()
        table = torch.zeros(n_head, 3, 2)  # H, region, audio/AU
        table[:, 0, 0] = init_strength
        table[:, 1, 1] = init_strength
        self.table = nn.Parameter(table)

    def forward(self, region_ids, n_tokens):
        if n_tokens != 9:
            raise ValueError('SZ-PAB currently requires the 9-token batch path')
        token_map = self.table.new_zeros(2, 9)
        token_map[0, 0] = 1
        token_map[1, 2:7] = 1
        return (self.table[:, region_ids, :] @ token_map).unsqueeze(0)


def region_stats(attention, region_ids):
    if attention.ndim != 4 or attention.shape[-1] != 9:
        raise ValueError('Expected attention[B,L,N,9]')
    if region_ids.numel() != attention.shape[-2]:
        raise ValueError('Region count must match current Gaussian count')
    att = attention[:, -1]  # head 已在 transformer 中平均。
    audio, au = att[..., 0], att[..., 2:7].sum(-1)
    out = {'zero': att.sum() * 0.0, 'region_ids': region_ids}
    for name, region in (('upper', 1), ('mouth', 0)):
        mask = region_ids == region
        count = int(mask.sum().detach().cpu())
        out[name + '_count'] = count
        out[name + '_audio'] = audio[:, mask].mean(-1) if count else None
        out[name + '_au'] = au[:, mask].mean(-1) if count else None
    return out


def raar_loss(stats, margin=0.05):
    loss = stats['zero']
    if stats['upper_count']:
        loss = loss + F.relu(margin + stats['upper_audio']
                            - stats['upper_au']).mean()
    if stats['mouth_count']:
        loss = loss + F.relu(margin + stats['mouth_au']
                            - stats['mouth_audio']).mean()
    return loss
```

本实现的 ROI 外扩比例、脸颊锚点、每头每区两模态的 B 表，是为了补全论文描述而给出的具体设计，不是从原代码中发现的原始实现。ROI 必须在固定参考图上确认嘴、眉眼鼻及 AU6 脸颊位置；确认后冻结。未采用深度遮挡判断，投影背侧点可能共享分区；这属于当前 canonical 投影先验的近似，若出现背侧误分影响再增加可见性过滤，不把它扩展为本轮额外工程。

## 5. 第三步：把 B 接到 softmax 前

### 5.1 `scale_dot_product_attention.py`

仅改签名，并在原第 31 行后加两行，其余计算保持现状：

```python
def forward(self, q, k, v, mask=None, e=1e-12, attn_bias=None):
    batch_size, head, length, d_tensor = k.size()
    k_t = k.transpose(2, 3)
    score = (q @ k_t) / math.sqrt(d_tensor)
    if attn_bias is not None:
        score = score + attn_bias.to(device=score.device, dtype=score.dtype)
    if mask is not None:
        score = score.masked_fill(mask == 0, -10000)
    score = self.softmax(score)
    return score @ v, score
```

### 5.2 `multi_head_attention.py`

将签名和内部调用分别改为：

```python
def forward(self, q, k, v, mask=None, attn_bias=None):
    # 以下是原函数内部替换的一行，其他 QKV 投影/拆头/合头代码保留。
    out, attention = self.attention(q, k, v, mask=mask, attn_bias=attn_bias)
```

### 5.3 `transformer.py`

顶部增加：

```python
from utils.sz_pab import RegionAttentionBias
```

在 `Spatial_Audio_Attention_Layer.__init__()` 中增加：

```python
self.region_bias = RegionAttentionBias(args.n_head, getattr(args, 'sz_pab_init', 0.0))
```

将 Layer 的 forward 签名改为 `forward(self, x, enc_source, region_ids=None)`，原 `_x=x` 后、`enc_dec_attention` 前替换为：

```python
attn_bias = None
if getattr(self.args, 'use_sz_pab', False):
    if region_ids is None or region_ids.numel() != x.shape[1]:
        raise RuntimeError('Missing or mismatched SZ regions')
    attn_bias = self.region_bias(region_ids, enc_source.shape[1])
x, att = self.enc_dec_attention(q=x, k=enc_source, v=enc_source,
                                mask=None, attn_bias=attn_bias)
```

Module 的 forward 签名改为 `forward(self,x,enc_source,region_ids=None)`，循环调用改为 `x,att=layer(x,enc_source,region_ids=region_ids)`。保留原来的 head 平均及 layer 拼接，返回 attention 仍为 `[B,L,N,9]`。

这样 B 的形状是 `[1,H,N,9]`，在 batch 上广播；audio/AU 之外的 blink、camera、null 偏置为零。所有区域的 B 初始为零，之后可学习。必须在 softmax 前加有限值，不能用硬屏蔽代替。§11.2 中用 1.0 构造偏好是数值测试，与正式训练的零初始化分开。

## 6. 第四步：deformation 用固定区域，替换旧统计块

`scene/deformation.py` 顶部增加：

```python
from utils.sz_pab import CanonicalZones, region_stats
```

`Deformation.__init__()` 中增加：

```python
self.sz_regions = CanonicalZones()
self.sz_context = None
```

在 `attention_query_audio_batch()` 中找到原 `x, attention = self.transformer(enc_x, enc_source)`，替换为：

```python
region_mode = getattr(self.args, 'sz_region_mode', 'legacy')
loss_mode = getattr(self.args, 'sz_loss_mode', 'legacy')
if region_mode not in ('legacy', 'canonical'):
    raise ValueError('Invalid sz_region_mode')
if loss_mode not in ('legacy', 'per_frame'):
    raise ValueError('Invalid sz_loss_mode')
if getattr(self.args, 'use_sz_pab', False) and region_mode != 'canonical':
    raise ValueError('Enable canonical regions before SZ-PAB')
if loss_mode == 'per_frame' and region_mode != 'canonical':
    raise ValueError('Use canonical regions for the new per-frame RAAR')
region_ids = (self.sz_regions(rays_pts_emb[..., :3])
              if region_mode == 'canonical' else None)
x, attention = self.transformer(enc_x, enc_source, region_ids=region_ids)
self.sz_context = (region_stats(attention, region_ids)
                   if region_ids is not None else None)
```

**保留紧随其后的旧统计块**（备份 `:248–288`），仅把执行条件增加 `and loss_mode == 'legacy'`。块内部生成 upper/mouth mask 的部分改为：legacy 区域调用原 `generate_3d_point_masks_from_coords()`；canonical 区域使用 `upper_mask=region_ids==1`、`mouth_mask=region_ids==0`。其余原来的统计顺序和跨 batch 聚合方式原样保留。这样 §12 的兼容检查可以执行原算法，也能在仅更换分区时保留原 loss。后面的 `debug_attn` 块保留。

服务器训练器原来读取的四个属性继续服务 legacy loss；§8 的新 `sz_context` 只在 per_frame 分支参与新 loss。不能同时相加。新统计保存每帧 `[B]` 均值，先 hinge 再跨 batch 平均；旧分支保留原有计算，以便单独测量这种变化的影响。

外层 deformation 仍返回原来的六项，Gaussian 偏移预测不改。每次 fine forward 对当前 xyz 重新分类，所以不需要维护点级缓存；训练保持原有 `only_infer=False`。

## 7. 第五步：Scene 固定参考帧，并保存分区定义

### 7.1 一次构建或加载

在 `Scene.__init__()` 末尾（`load_ply/load_model` 或 `create_from_pcd` 完成之后）加入以下代码。`gaussians._deformation.deformation_net.args` 就是模型 hidden 参数对象，不依赖 Scene 的 ModelParams 是否带模块开关。

```python
from pathlib import Path
import numpy as np
import torch
from utils.sz_pab import build_zone_definition

dn = self.gaussians._deformation.deformation_net
need_sz = (getattr(dn.args, 'use_sz_pab', False)
           or getattr(dn.args, 'use_attention_constraint', False))
need_sz = need_sz and getattr(dn.args, 'sz_region_mode', 'legacy') == 'canonical'
if need_sz:
    region_file = None
    if self.loaded_iter:
        # load_model 处也应使用同一 resolved checkpoint 目录。
        folder = ('coarse_iteration_' if load_coarse else 'iteration_') + str(self.loaded_iter)
        candidate = Path(self.model_path) / 'point_cloud' / folder / 'sz_regions.pt'
        if candidate.exists():
            region_file = candidate
    if region_file is not None:
        definition = torch.load(str(region_file), map_location='cpu')
    else:
        if getattr(dn, 'sz_checkpoint_has_bias', False):
            raise RuntimeError('SZ-PAB checkpoint is missing sz_regions.pt')
        # 新训练或显式迁移旧权重时，用一张固定训练帧初始化。
        # 后续加载新 checkpoint 必须有 sz_regions.pt，不能重新选一张图。
        ref_index = 0
        info = self.train_camera.dataset[ref_index]
        ref_camera = self.train_camera[ref_index]
        lms_path = Path(info.full_image_path).with_suffix('.lms')
        landmarks_xy = np.loadtxt(str(lms_path))
        definition = build_zone_definition(ref_camera, landmarks_xy,
                                           frame_path=info.full_image_path)
    dn.sz_regions.load_definition(definition)
```

实施时注意两个直接影响正确性的点：

- **关键点匹配用 `info.full_image_path`**。`scene/dataset.py:168` 将 Camera.image_name 改写成 dataset index，不能据它猜原始帧编号；否则相机和 lms 可能错配。
- lms 必须是当前 Camera 尺寸的 `(x,y)`。当前 reader 以第 0 列作横向、第 1 列作纵向计算裁剪；若服务器设置了额外缩放，在传入前按原图宽高同比缩放。构建后导出一次参考图叠加检查，不需要重新做数据预处理。

对新 checkpoint：一旦检测到其 state_dict 含 `.region_bias.table`，且启用了区域模块，却找不到同目录 `sz_regions.pt`，应报错；只有旧权重迁移或全新训练允许构建。无论是否走 legacy 迁移，在 `GaussianModel.load_model()` 的 `torch.load` 后加 `self._deformation.deformation_net.sz_checkpoint_has_bias = any(k.endswith('.region_bias.table') for k in weight_dict)`，供上述检查使用。不要无条件把新 checkpoint 丢失元数据解释为“重新初始化”。

### 7.2 保存

`Scene.save()` 中，原 `self.gaussians.save_deformation(point_cloud_path)` 后增加：

```python
dn = self.gaussians._deformation.deformation_net
if dn.sz_regions.ready:
    torch.save(dn.sz_regions.definition(),
               os.path.join(point_cloud_path, 'sz_regions.pt'))
```

Scene 中需要使 torch 在 save() 可见：将 `import torch` 放到文件顶部。若服务器还使用 `chkpnt*.pth` 做中断恢复，把同一 `definition()` 放入其已有 checkpoint 载荷，恢复后调用 `load_definition()`；不要只保存 iteration 目录却漏掉实际使用的恢复路径。

固定的是参考相机和二维 ROI。训练时点位置可以跨固定边界换区，这是合理的；不再依赖点云 min/max，增密后新点也使用相同定义。

## 8. 第六步：renderer 输出统计，训练器只加一次 RAAR

在 `gaussian_renderer/__init__.py` 返回字典之前增加：

```python
sz = pc._deformation.deformation_net.sz_context if stage == 'fine' else None
```

在返回字典内增加 `"sz": sz`。现有 `"attention": attention` 保留。

在**服务器现有训练器**中定位 fine 渲染输出和 `loss.backward()`：

```bash
rg -n 'loss\.backward|render_from_batch|use_attention_constraint|audio_attn_upper|au_attn_upper|raar' --glob '*.py' .
```

已根据用户命令确认训练入口是 train.py。以下片段放在 train.py 总损失已算好、backward 尚未执行的位置。`output` 替换为现有 renderer 输出变量名，`opt` 为现有 OptimizationParams 对象：

```python
from utils.sz_pab import raar_loss

loss_raar = loss.new_zeros(())
dn = gaussians._deformation.deformation_net
if (stage == 'fine' and opt.attn_constraint_weight > 0
        and getattr(dn.args, 'sz_loss_mode', 'legacy') == 'per_frame'):
    if output['sz'] is None:
        raise RuntimeError('RAAR requires use_attention_constraint=True')
    loss_raar = raar_loss(output['sz'], margin=opt.attn_constraint_margin)
    loss = loss + opt.attn_constraint_weight * loss_raar
# 继续原有 loss.backward() 和 optimizer 更新。
```

原命令已经启用 attention constraint：保留旧约束代码，并增加 `sz_loss_mode=='legacy'` 条件；以上新块只在 `per_frame` 执行。每次 forward 总损失只加入一个约束分支，权重均为 0.001，不另加 lambda_raar。`gaussians` 替换为 train.py 现有 GaussianModel 变量名。现有 AU loss 分支仍使用 0.1。日志记录当前区域模式和 loss 模式。

新 bias 参数名不含 `grid`，会被 `deformation.py::get_mlp_parameters()` 纳入原 deformation 参数组。第一次训练检查 bias 参数 ID 存在于 optimizer，并在一轮 backward 后检查梯度；不要另外创建重复参数组。

RAAR 本轮采用末层 head 平均 attention，定义为：

```text
upper: mean_batch ReLU(m + mean_points(audio) - mean_points(sum_AUs))
mouth: mean_batch ReLU(m + mean_points(sum_AUs) - mean_points(audio))
L_RAAR = upper + mouth
```

不对 ZS 加固定方向约束。空区域在代码中跳过，日志应提示；若所有 batch 都为空，不算接入成功。

## 9. 旧权重如何处理：建议先从头训练新实验

**推荐执行路径：使用现有训练命令，从头训练到新的输出目录，只更换配置。** 这样不需要把旧 optimizer 状态迁移到新增参数后的模型；原实验目录作为现有基线保留。

如果需要加载旧 `deformation.pth` 初始化/渲染：在 `GaussianModel.load_model()` 中，将原 `self._deformation.load_state_dict(weight_dict)` 替换为以下键检查及加载。这个检查只放在明确允许 legacy 的加载路径，不是所有新模型一律宽松加载：

```python
target = self._deformation.state_dict()
missing = set(target) - set(weight_dict)
unexpected = set(weight_dict) - set(target)
allowed = {k for k in target if k.endswith('.region_bias.table')}
if unexpected or missing - allowed:
    raise RuntimeError('Checkpoint mismatch: missing=%s unexpected=%s'
                       % (sorted(missing), sorted(unexpected)))
if missing:
    # 真正的旧版本应完整缺失这些新增参数；部分缺失通常是坏 checkpoint。
    if missing != allowed:
        raise RuntimeError('Partially missing SZ-PAB parameters')
    self._deformation.load_state_dict(weight_dict, strict=False)
else:
    self._deformation.load_state_dict(weight_dict, strict=True)
```

同名 shape 不符仍会报错。新模型权重严格加载；旧模型迁移时新增 table 为零。严格验证旧输出等价时必须同时使用 legacy 区域、legacy loss、关闭 B，详见 §12。开启新区域或训练后的 B 都属于新模型行为，必须评估。

加载旧训练 checkpoint 继续训练时，使用服务器已有“加载模型但重建 optimizer”的功能；若没有，先采用本节推荐的从头训练路径。本轮不扩展通用 optimizer 迁移系统。

## 10. 与创新点直接相关的诊断，只做这几项

### 10.1 固定区域图与真实注意力图

原 renderer 可视化分支中，按区域模式选择掩码：canonical 模式执行下面代码，legacy 模式保留原 `generate_3d_point_masks_from_coords(pc.get_xyz,...)`：

```python
region_ids = pc._deformation.deformation_net.sz_regions(pc.get_xyz)
upper_mask = region_ids == 1
mouth_mask = region_ids == 0
```

只在区域模块启用且 ready 时执行；原基线未启用时保留原诊断或跳过。这样显示区域与 B/RAAR 使用区域一致。

用于展示真实跨模态注意力时，原 cam 图 `[...,5]` 改为 `[...,7]`，null 图 `[...,6]` 改为 `[...,8]`；各 min-max 分母用 `.clamp_min(1e-8)`，另显示 `attention[:, -1, :, 2:7].sum(-1)` 的 AU 总注意力。此修改仅为防止 SZ-PAB 验证被错误热力图误导。

备份里的 `scripts/ideal_au_attention_on_frame.py` 用手工高斯分布生成解剖先验示意图，没有读取模型真实 attention；可用于画示意，**不能用作 SZ-PAB 已生效的验证结果**。

### 10.2 首个 fine batch 的日志

保存以下数值，不增加独立监控系统：

- `upper_count`、`mouth_count`；
- upper/mouth 的 audio 与五 AU 概率总和；
- `loss_raar`、`attn_constraint_weight=0.001`、`attn_constraint_margin=0.05`；
- 每层 `region_bias.table` 的值及梯度范数；
- 五个 AU 输入在一个已知激活帧的实际值。

梯度检查必须在 `loss.backward()` 后、`zero_grad()` 前进行。若所有项恰好满足 margin，单独 RAAR 梯度可以为零；用一个构造的违例样本验证方向，不能要求每步都非零。

## 11. 服务器执行顺序与最小验收

### 11.1 按这个顺序改

1. 先按 §12.1 保留服务器原版，再完成 §3–§4：参数、新配置、新核心文件。
2. 完成 §5–§7：attention、deformation、Scene 初始化和保存。
3. 完成 §8：renderer 到现有训练器的 RAAR 接线；检查旧 attention loss 是否重复。
4. 先执行 §12 的兼容检查与逐项实验；确需旧权重时按 §9 显式迁移。
5. 完成 §10 诊断，并按 §13 在验证后生成反馈；通过后继续下一项。

所有代码修改都在服务器项目根目录完成，不把 `E:/...` 当服务器路径。先执行语法检查：

```bash
python -m py_compile utils/sz_pab.py utils/params_utils.py arguments/sz_pab_64_dim_1.py arguments/__init__.py scene/deformation.py scene/__init__.py scene/transformer/transformer.py scene/transformer/multi_head_attention.py scene/transformer/scale_dot_product_attention.py gaussian_renderer/__init__.py
```

### 11.2 核心数值检查

在服务器根目录执行以下完整命令；通过文件路径加载低层 attention，避免牵扯不相关的 Scene 初始化：

```bash
python - <<'PY'
import importlib.util
from pathlib import Path
import torch
from utils.sz_pab import CanonicalZones, RegionAttentionBias, region_stats, raar_loss

p = Path('scene/transformer/scale_dot_product_attention.py')
spec = importlib.util.spec_from_file_location('sz_attention_check', p)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
attention = module.ScaleDotProductAttention()

torch.manual_seed(0)
q = torch.randn(1, 2, 3, 8)
k = torch.randn(1, 2, 9, 8)
v = torch.randn(1, 2, 9, 8)
y0, a0 = attention(q, k, v)
y1, a1 = attention(q, k, v, attn_bias=torch.zeros(1, 2, 3, 9))
assert torch.allclose(y0, y1, atol=1e-6)
assert torch.allclose(a0, a1, atol=1e-6)

ids = torch.tensor([0, 1, 2])
bias = RegionAttentionBias(2, 1.0)
_, a = attention(torch.zeros_like(q), torch.zeros_like(k), v,
                 attn_bias=bias(ids, 9))
assert torch.allclose(a, torch.softmax(bias(ids, 9), -1), atol=1e-6)
assert a[0, 0, 0, 0] > 1 / 9
assert a[0, 0, 1, 2:7].sum() > 5 / 9
assert torch.allclose(a[0, 0, 2], torch.full((9,), 1 / 9))
assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)))

# 故意构造大 margin，使两个主区均有违例，验证 loss 的梯度。
stats = region_stats(a.mean(1).unsqueeze(1), ids)
loss = raar_loss(stats, margin=0.9)
loss.backward()
assert bias.table.grad is not None
assert torch.isfinite(bias.table.grad).all()
assert bias.table.grad.abs().sum() > 0
assert (bias.table.grad[:, 0, 0] < 0).all()  # 梯度下降提高 mouth/audio。
assert (bias.table.grad[:, 1, 1] < 0).all()  # 梯度下降提高 upper/AU。

# 固定分区在点数变化后继续使用同一边界；不维护点级标签。
zones = CanonicalZones()
zone_map = torch.full((5, 5), 2, dtype=torch.uint8)
zone_map[2, 1] = 0
zone_map[2, 3] = 1
zones.load_definition(dict(version=1, projection=torch.eye(4),
                           view=torch.eye(4), zone_map=zone_map))
xyz = torch.tensor([[-0.5, 0, 0.5], [0.5, 0, 0.5], [0, 0, 0.5]])
assert torch.equal(zones(xyz), ids)
assert torch.equal(zones(xyz.repeat(2, 1)), ids.repeat(2))
reloaded = CanonicalZones()
reloaded.load_definition(zones.definition())
assert torch.equal(reloaded(xyz), ids)
print('SZ-PAB bias / RAAR gradient / fixed region definition: PASS')
PY
```

这验证核心公式；还需在实际 fine batch 检查固定区域、配置到达、参数被 optimizer 更新和 checkpoint 保存恢复。

### 11.3 训练启动方式

在服务器完成上述代码修改、按 §3.3 新建固定配置，并通过 §12 的兼容检查和分区检查后，以下命令用于完整候选方案。逐项实验使用 §12 对应的独立配置和输出目录：

```bash
cd /data/CTT/GaussianTalker_AU_loss--_att_constraint
python -u train.py \
  -s /data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new \
  --model_path /data/CTT/GaussianTalker_AU_loss--_att_constraint/output/loss_same_att_constraint_sz_pab/MEAD_long_new \
  --configs arguments/sz_pab_64_dim_1.py \
  --port 6026 \
  > train_log_MEAD_long_new_sz_pab.txt 2>&1
```

AU、JAANet、checkpoint、debug 和 fine tuning 参数均从配置读取，不再逐个追加。输出使用新的 `loss_same_att_constraint_sz_pab/MEAD_long_new`，与同样在 long_new 上训练的原算法基线作对照；已有 W028 实验只作历史记录。`-u` 使重定向日志及时刷新。

启动时在 merge_hparams 之后打印最终配置，核对表 §3.3 中的值；尤其要看到 `use_sz_pab=True`、`use_attention_constraint=True`、`use_au_loss=True`、`au_loss_weight=0.1`、`attn_constraint_weight=0.001`、`attn_constraint_margin=0.05`。第一次跑到几个 fine step 后确认：两主区非空、RAAR 进入总 loss、bias 确实更新，再继续原定训练预算。不要只跑 coarse 阶段就判断本模块无效。

同时打印 `source_path` 和 `validation_source_path`，两者都应指向 `/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new`。确认训练实际读取 `transforms_train.json`、验证实际读取 `transforms_val.json`；训练命令无需再次追加验证路径参数。

新模型渲染使用服务器原渲染命令，并使用新模型目录及新配置。确认同 iteration 目录中同时有 `deformation.pth` 和 `sz_regions.pt`。

### 11.4 只做必要效果比较

按 §12 先逐项验证，再比较“服务器现有完整方案”与“固定区域+B+RAAR 新方案”，使用相同身份、音频、AU 轨迹、相机、训练预算与其余模块设定。观察 AU1/2/4/6/9 单独编辑及组合时的目标区域响应、AU6 脸颊/嘴角耦合、口型是否被破坏。

需要隔离模块贡献时，再用相同 AU 输入训练四组：B/RAAR 都关、只开 B、只开 RAAR、都开。两者的开关分别为 `use_sz_pab` 和 `attn_constraint_weight`；只开 B 时 `use_attention_constraint=True` 也可保留用于统计，`attn_constraint_weight=0`；只开 RAAR 时 B 关闭但 `use_attention_constraint=True`。本轮正式新方案权重固定为 `0.001`。

直接复用备份现有 `scripts/eval_expression_fidelity.py`、`scripts/compute_au_jerk.py` 和服务器原同步/画质评测，不重写评测框架。先用实际生成视频提取 AU，不是比较输入控制 CSV 自身。可按已有脚本接口执行：

```bash
python scripts/eval_expression_fidelity.py --ref_au results/target.csv --base_au results/baseline_detected.csv --cond_au results/szpab_detected.csv --au_select_cols AU01_r,AU02_r,AU04_r,AU06_r,AU09_r --save_json results/szpab_au_comparison.json
python scripts/compute_au_jerk.py --input results/szpab_detected.csv --au_select_cols AU01_r,AU02_r,AU04_r,AU06_r,AU09_r --normalize_openface --save_json results/szpab_jerk.json
```

上面 results 文件名是建议输出名，应指向同一目标轨迹/生成视频的实际 AU 结果。所有曲线统一到同一强度范围。AU-Jerk 仅作为辅助指标，不把“更平滑”当作区域控制正确的替代证据。

最终验收只看四件事：**固定分区语义正确；B 真正在 softmax 前生效且可学习；RAAR 只加入一次并有正确梯度；相同控制条件下区域响应改善且口型可用。** 本文代码示例完成了静态核验，服务器实际训练效果由执行后的对照结果确认。

## 12. 必须增加：原版保留、逐项启用与回退

### 12.1 修改服务器代码之前保留原版

在原项目根目录执行，保存本轮将涉及的完整源码与训练入口：

```bash
cd /data/CTT/GaussianTalker_AU_loss--_att_constraint
snapshot_dir=/data/CTT/sz_pab_baselines/MEAD_long_new_before_change
mkdir -p "$snapshot_dir"
test ! -e "$snapshot_dir/source.tar.gz" || exit 1
tar -czf "$snapshot_dir/source.tar.gz" train.py render.py arguments scene gaussian_renderer utils
```

将用户原始训练命令、原实验 `cfg_args`、原训练日志和已记录的随机种子也保存到该目录。保留历史 `output/loss_same_att_constraint/W028`。本轮必须用原算法在 long_new 的 transforms_train.json 上训练一份匹配预算/种子的基线，保存到独立目录（例如 `output/loss_same_att_constraint/MEAD_long_new_baseline`）；已有符合条件的 long_new 基线可复用。之后在相同 transforms_val.json 上比较基线和候选，不直接比较 W028 训练模型与 long_new 训练模型。

原版模型必须使用原版代码生成基线结果；所有新变体使用相同音频、AU、相机、帧范围、检测器和指标单位。单张临时截图不作为基线。原版种子未知时，补跑一个有记录种子的原版对照；原版已有结果仍可作为参考，但不要把不同种子差异都归因到模块。

需要执行原版时，将 source.tar.gz 解压到独立参考代码目录，沿用服务器现有依赖和绝对数据路径；原 JAANet 权重路径保持不变。回退使用该目录的原代码与原 checkpoint，避免把未完成的新代码覆盖回正在训练的目录。

### 12.2 四步启用，每一步有独立输出

在 §3.3 新配置基础上，给不同实验单独保存配置文件。下面代码仅写在文档中；在服务器执行后创建三个变体配置：

```bash
python - <<'PY'
from pathlib import Path
variants = {
    'sz_pab_compat.py': dict(use_sz_pab=False,
                             sz_region_mode='legacy', sz_loss_mode='legacy'),
    'sz_pab_regions.py': dict(use_sz_pab=False,
                              sz_region_mode='canonical', sz_loss_mode='legacy'),
    'sz_pab_bias.py': dict(use_sz_pab=True,
                           sz_region_mode='canonical', sz_loss_mode='legacy'),
}
for name, update in variants.items():
    path = Path('arguments') / name
    if path.exists():
        raise FileExistsError(str(path))
    body = (
        'from pathlib import Path\nimport runpy\n'
        "base = runpy.run_path(str(Path(__file__).with_name('sz_pab_64_dim_1.py')))\n"
        "ModelHiddenParams = dict(base['ModelHiddenParams'])\n"
        "OptimizationParams = dict(base['OptimizationParams'])\n"
        "ModelParams = dict(base['ModelParams'])\n"
        "TrainingParams = dict(base['TrainingParams'])\n"
        'ModelHiddenParams.update(' + repr(update) + ')\n'
    )
    path.write_text(body, encoding='utf-8')
PY
```

| 步骤 | 配置 | 区域 | B | attention loss | 对比对象 |
|---|---|---|---|---|---|
| C0 兼容检查 | `sz_pab_compat.py` | 原坐标阈值 | 关闭 | 原函数和聚合顺序 | 同 checkpoint 的完整原版 |
| C1 仅分区 | `sz_pab_regions.py` | 固定 canonical | 关闭 | 保留原函数/聚合，换区域 | C0 的匹配训练结果 |
| C2 再加 B | `sz_pab_bias.py` | 固定 canonical | 开启，零初始化 | 与 C1 相同 | C1 和原基线 |
| C3 完整候选 | `sz_pab_64_dim_1.py` | 固定 canonical | 开启，零初始化 | 新 per_frame RAAR | C2 和原基线 |

C0 先加载同一个旧 checkpoint，对同一批相机和 AU 比较输出。相同环境且无随机渲染时应近似一致；浮点图像可先用 `atol=1e-4, rtol=1e-4` 检查，再对比原版重复渲染的数值波动。出现明显可见差异或超出原版波动时，先检查旧算法路径、配置与权重迁移。**C0 不通过时不进入 C1。** 需要训练对照时，C0 保持原训练预算/种子。

C1/C2/C3 均从相同初始化协议开始训练，使用独立输出目录，例如 `output/sz_pab_C1/MEAD_long_new`、`output/sz_pab_C2/MEAD_long_new`、`output/sz_pab_C3/MEAD_long_new`。每一步只更换表中所列项；沿用 AU loss=0.1、attention weight=0.001、margin=0.05。配对训练固定原训练器种子设置，并在第一次创建模型/采样之前生效。不要把 C2 的中途状态加载给 C3 后与从头训练的 C2 直接比较。

每个候选既与前一步比较，也与完整原基线比较，避免每步小退化累加。前一步退化时先定位原因，不把后一步当作修复证据。

### 12.3 何时评估，何时才能说变差

**本轮训练和验证的唯一数据根目录：**

```text
/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new
```

服务器 agent 先确认：该目录中的 `transforms_train.json` 和 `transforms_val.json` 是否属于同一身份、相机/点云是否一致、两个划分是否有帧重叠。目录名本身不能证明身份匹配或无数据泄漏。训练只读 `transforms_train.json`，验证只读 `transforms_val.json`；若两个划分重叠，报告数据划分异常，不能据此选择参数。

若 long_new 的训练/验证身份或坐标不一致，不要把身份/姿态差异导致的 PSNR、LPIPS 下降归因于 SZ-PAB；先生成 NON_COMPARABLE 说明，报告具体不兼容项。需要修正数据划分或明确坐标对齐方案后，才能做量化验证；不擅自修改用户的训练数据目录。

**在现有 train.py 中确认同一数据根目录的训练/验证接线：** 当前读取器会从 `source_path` 分别读取 `transforms_train.json` 和 `transforms_val.json`，因此不需要另建外部验证 Scene。若服务器评估包装需要显式取得验证数据，可复用当前 Scene 的 `getTestCameras()`；不要重新创建点云或覆盖训练模型。示例检查代码：

```python
from pathlib import Path

assert Path(args.source_path).resolve() == Path(args.validation_source_path).resolve()
validation_cameras = scene.getTestCameras()
```

这里 `scene` 是训练已经创建的 Scene，`args` 是合并配置后的完整参数。验证入口遍历 `validation_cameras`，audio/AU、相机、GT 都来自 MEAD_long_new 的 `transforms_val.json`；训练入口仍使用同一 Scene 的 train cameras（`transforms_train.json`）。固定验证帧 ID/顺序，GT 必须逐帧对齐，不能把该目录的全部 gt_imgs 与验证子集随意配对。

验证加载不要新建一个会覆盖训练模型的 Scene，不调用 set_aabb/create_from_pcd/load_model 改写当前 GaussianModel，也不重新生成 canonical 分区。沿用训练模型保存的固定分区。实际验证在当前训练步的 backward/optimizer 更新完成后执行，`torch.no_grad()`、eval 模式，结束后恢复原 train/eval 状态；不进行 optimizer 更新、不把验证帧加入训练 DataLoader。C0 原版验证时也需使用相同数据加载协议，但保留原模型算法。

在现有评估包装中固定 `source_path`、`validation_source_path`（两者相同）、训练/验证帧清单散列、身份确认结果和检测器设置，并写入反馈元信息。不为了观察效果而更换训练数据或重建 canonical 区域。

沿用现有每 1000 步保存 checkpoint 的设置。该配置 `coarse_iterations=7999`，新增动态模块在 fine 阶段生效；8000 步只适合检查接线和有限值，优先在 **9000、10000 步**做效果对比。实际由服务器 train.py 的 stage 切换决定。

每次渲染相同固定验证片段，跑服务器已有 AU/同步/画质指标，按 §13 生成反馈。1000–7000 步的 coarse 指标可以留档，但不用于宣称 SZ-PAB 的动态控制改善。比较时 iteration、stage、帧范围必须匹配；如果原基线只有 10000 步结果，9000 步只能标为观察，不与 10000 步硬判退化。

### 12.4 效果变差后的操作

| 最先发生退化的步骤 | 优先检查 | 下一次实验 |
|---|---|---|
| C0 | 旧代码是否保留、参数是否一致、加载的 checkpoint 是否相同 | 修复兼容路径，重新做 C0 |
| C1 | lms/相机对应、坐标/尺度、嘴部过渡带、AU6 脸颊覆盖 | 调整并冻结参考 ROI，重复 C1 |
| C2 | 学到的 bias 范围、audio/AU 概率、同步变化 | 关闭 B 回到 C1；若确需重试，只调整一项 B 设定 |
| C3 | per-frame hinge 是否过强、是否重复加入 loss | 回到 C2；另开实验将权重 0.001 降到 0.0005 或 0，AU loss 保持 0.1 |

一个 checkpoint 超过阈值就给出警告；在两个匹配的 fine checkpoint 都退化，或视频已出现明显口型破坏时，保留当前最佳原版/前一步模型，暂停推进新方案，检查对应分支。单次小变化也可能来自训练波动，不自动写成统计结论。

回退分两种：实验回退是在同一份改造代码中切回已验证的 C0/C1/C2 配置并使用与其匹配的权重；**完整回退是原代码快照+原配置+原 checkpoint**。只关闭 `use_sz_pab` 不能完成完整回退。已训练的新 checkpoint 不因改开关就等价于原模型。

## 13. 必须增加：效果退化反馈

### 13.1 反馈范围和触发条件

按本文在服务器接入后，反馈写入服务器控制台、`feedback.json` 和 `feedback.md`。当前对话没有连接服务器，不会自动收到服务器日志；可以将生成的反馈内容带回本对话继续分析。无需增加消息发送服务。

训练日志中的 NaN/Inf、主区域全空、缺失分区定义、参数没有进入 optimizer，属于接线异常；在训练器已有日志中明确打印 `[SZ-PAB][ENGINEERING_ERROR]`、iteration、区域/loss 模式及对应数值。它们不等同于视觉效果退化，也不能被当作“训练正常”。实际效果反馈需要验证集评估，不能只用训练总 loss 推断。

预设以下**工程预警阈值**，用于及时反馈，不代表论文给定阈值或统计显著性。实验开始前固定；若已知原版正常波动范围，可在实验开始前调整并留档。

| 指标 | 变差方向 | 相对完整基线的预警条件 |
|---|---|---|
| AU_MAE（AU 强度统一为 0–1） | 增大 | 增量 > max(0.005，基线绝对值的 5%) |
| PSNR | 降低 | 降低 > 0.3 dB |
| LPIPS（图像统一为同一范围） | 增大 | 增量 > max(0.005，基线绝对值的 5%) |
| LSE_D | 增大 | 增量 > 0.2 |
| Sync | 降低 | 降低 > 0.2 |
| SSIM | 降低 | 降低 > 0.005 |
| AU_Jerk（0–1 AU、相同 FPS） | 增大 | 增量 > max(0.0001，基线绝对值的 10%) |

AU_MAE、PSNR、LPIPS、LSE_D 为本轮必需指标；Sync、SSIM、AU_Jerk 有结果则同时检查。缺少任一必需指标，报告标记 INCOMPLETE，不能给出 NO_ALERT。即使全部指标没有超过阈值，也只说明“本次检查未发现超阈退化”，不代表效果已改善或每一帧都正常。

### 13.2 统一评估结果格式

在服务器现有评估流程末尾，把真实结果整理为两份 JSON：同 iteration 原版 `results/MEAD_long_new/10000/baseline.json` 和候选 `results/MEAD_long_new/10000/candidate.json`。C1/C2/C3 各自保存候选结果。两者都必须在 MEAD_long_new 的 `transforms_val.json` 上重新评估；原 MEAD_W028 指标只作为历史基线，不能与新训练集结果直接混比。元信息中 `eval_id` 应包含训练/验证帧清单、音频、AU、相机轨迹、检测器版本的固定标识或散列。

格式示例，null 必须用实际测量结果替换；没有测量的指标继续留 null，不能编造：

```json
{
  "meta": {
    "subject": "MEAD_long_new",
    "eval_id": "MEAD_long_new_validation_v1",
    "validation_source_path": "/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new",
    "iteration": 10000,
    "stage": "fine",
    "frames": 250,
    "seed": 42,
    "units_id": "AU01_images01_25FPS_v1"
  },
  "metrics": {
    "AU_MAE": null,
    "PSNR": null,
    "LPIPS": null,
    "LSE_D": null,
    "Sync": null,
    "SSIM": null,
    "AU_Jerk": null
  }
}
```

250 帧、种子 42 仅为格式示例，必须改为真实值。JSON 要记录实际种子，不可为了通过比较而给不同训练填写相同种子。两个评估的输入、单位、帧数和迭代不一致时，报告 NON_COMPARABLE，先统一协议。

已有结果的字段映射：

- `eval_expression_fidelity.py` 对照 JSON 的 `baseline.AU_metrics.AU_MAE_mean` → baseline 的 AU_MAE；`conditioned.AU_metrics.AU_MAE_mean` → candidate 的 AU_MAE。先确保控制轨迹和检测轨迹都归一到 0–1。
- `eval_reconstruction.py` 的 `Image_metrics.PSNR/LPIPS/SSIM` → 对应模型的同名指标；读取其 `missing_metrics`，缺失时保持 null。
- `compute_au_jerk.py` 的 `AU_Jerk_L2` → AU_Jerk；baseline/candidate 都使用同一 AU 列和 `--normalize_openface` 规则。
- Sync、LSE_D 从服务器现有同步评估的真实输出取得；字段名以其实际格式为准，映射后记录固定检测器配置。

此处只需在现有评估脚本/训练后的评估包装中补一个结果汇总步骤，不改动指标计算。所有文件夹由评估包装在写 JSON 前创建。

### 13.3 在服务器新建反馈脚本

下列代码完整保存为服务器 `scripts/check_sz_pab_regression.py`；本地不创建该代码文件。它使用标准库，输出每个指标的差值、阈值、状态和建议。

```python
import argparse
import json
import math
from pathlib import Path


RULES = {
    'AU_MAE': (1, 0.005, 0.05),
    'PSNR': (-1, 0.3, 0.0),
    'LPIPS': (1, 0.005, 0.05),
    'LSE_D': (1, 0.2, 0.0),
    'Sync': (-1, 0.2, 0.0),
    'SSIM': (-1, 0.005, 0.0),
    'AU_Jerk': (1, 0.0001, 0.1),
}
REQUIRED = {'AU_MAE', 'PSNR', 'LPIPS', 'LSE_D'}
EXPECTED_VALIDATION_SOURCE = (
    '/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new'
)
META_KEYS = ('subject', 'eval_id', 'validation_source_path',
             'iteration', 'stage', 'frames', 'seed', 'units_id')


def finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def compare(baseline, candidate):
    bmeta, cmeta = baseline.get('meta', {}), candidate.get('meta', {})
    mismatch = [key for key in META_KEYS
                if bmeta.get(key) is None or cmeta.get(key) is None
                or bmeta[key] != cmeta[key]]
    if (bmeta.get('validation_source_path') != EXPECTED_VALIDATION_SOURCE
            or cmeta.get('validation_source_path') != EXPECTED_VALIDATION_SOURCE):
        if 'validation_source_path' not in mismatch:
            mismatch.append('validation_source_path')
    rows, missing, worse = [], [], []
    bmetrics, cmetrics = baseline.get('metrics', {}), candidate.get('metrics', {})
    for name, (direction, abs_limit, rel_limit) in RULES.items():
        b, c = bmetrics.get(name), cmetrics.get(name)
        if not finite_number(b) or not finite_number(c):
            if name in REQUIRED:
                missing.append(name)
            rows.append(dict(metric=name, status='MISSING', baseline=b, candidate=c))
            continue
        delta = c - b
        threshold = max(abs_limit, abs(b) * rel_limit)
        regressed = direction * delta > threshold
        if regressed:
            worse.append(name)
        rows.append(dict(metric=name, baseline=b, candidate=c, delta=delta,
                         threshold=threshold,
                         relative_percent=(100 * delta / abs(b) if abs(b) > 1e-12 else None),
                         status='REGRESSION' if regressed else 'WITHIN_THRESHOLD'))
    if mismatch:
        status = 'NON_COMPARABLE'
        advice = '先统一验证输入、iteration、stage、随机种子和单位，再判断退化。'
    elif worse:
        status = 'REGRESSION'
        advice = ('保留原版和前一步模型；定位当前 C1/C2/C3 分支。'
                  '若缺指标则补评估；在下一个匹配 fine checkpoint 复查。')
    elif missing:
        status = 'INCOMPLETE'
        advice = '补齐必需评估指标，当前不能认定效果保持。'
    else:
        status = 'NO_ALERT'
        advice = '本次未发现超过工程阈值的退化；继续检查验证视频与后续 checkpoint。'
    return dict(status=status, meta=cmeta, non_comparable_fields=mismatch,
                missing_required_metrics=missing, regressed_metrics=worse,
                metrics=rows, advice=advice)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        baseline = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
        candidate = json.loads(Path(args.candidate).read_text(encoding='utf-8'))
        report = compare(baseline, candidate)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        report = dict(status='INCOMPLETE', advice='评估文件读取或结构错误：' + str(exc),
                      meta={}, metrics=[], regressed_metrics=[],
                      missing_required_metrics=sorted(REQUIRED),
                      non_comparable_fields=[])
    # 无效的非有限数只作为缺失，输出标准 JSON 的 null。
    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value
    report = clean(report)
    (output_dir / 'feedback.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    lines = ['# SZ-PAB 效果反馈', '', '**状态：' + report['status'] + '**', '',
             report['advice'], '',
             '退化指标：' + ', '.join(report['regressed_metrics']),
             '缺失必需指标：' + ', '.join(report['missing_required_metrics']),
             '不可比字段：' + ', '.join(report['non_comparable_fields']), '',
             '| 指标 | 基线 | 候选 | 候选-基线 | 预警幅度 | 状态 |',
             '|---|---|---|---|---|---|']
    for row in report['metrics']:
        lines.append('| {metric} | {baseline} | {candidate} | {delta} | {threshold} | {status} |'.format(
            **dict(row, delta=row.get('delta', ''), threshold=row.get('threshold', ''))))
    text = '\n'.join(lines) + '\n'
    (output_dir / 'feedback.md').write_text(text, encoding='utf-8')
    print(text, flush=True)
    return {'NO_ALERT': 0, 'REGRESSION': 2}.get(report['status'], 3)


if __name__ == '__main__':
    raise SystemExit(main())
```

### 13.4 评估完成后自动调用

服务器手动验证反馈时运行：

```bash
python scripts/check_sz_pab_regression.py \
  --baseline results/MEAD_long_new/10000/baseline.json \
  --candidate results/MEAD_long_new/10000/candidate.json \
  --output_dir results/MEAD_long_new/10000/feedback_C3
```

要在每次验证后自动反馈，在服务器已有评估完成并写完上述两份结果 JSON 的位置调用；`baseline_json_path`、`candidate_json_path`、`feedback_dir` 是该次实际文件路径：

```python
import subprocess
import sys

feedback = subprocess.run([
    sys.executable, 'scripts/check_sz_pab_regression.py',
    '--baseline', str(baseline_json_path),
    '--candidate', str(candidate_json_path),
    '--output_dir', str(feedback_dir),
], check=False)
print('[SZ-PAB] feedback return code:', feedback.returncode, flush=True)
```

返回码 0=未触发预警，2=发现退化，3=数据不足/不可比。控制台输出会进入现有重定向训练日志；不捕获子进程输出即可直接看到详细表格。评估在独立进程运行时，反馈进入其评估日志。不要把 code=3 当成功。反馈脚本不终止训练、不自动换模型，不给正在运行的实验改配置；依据报告在下一次实验中回退或调整。

建议反馈记录按 `身份/变体/iteration` 单独存储。若 9000 和 10000 步都出现同一指标退化，在结论中标注“连续两次 fine 验证退化，建议保留基线并回退当前新增项”；只评估一次时写“一次预警，待复查”。示例数字仅演示，不是实测：AU_MAE 0.100→0.112，则报告增大 12%，超过阈值 0.005；PSNR 33.0→32.5 则降低 0.5 dB，超过阈值 0.3 dB。

本轮仅更新本执行文档及原链接指向的文档副本。本地源码不改动；服务器效果需要执行评估后才能反馈。
