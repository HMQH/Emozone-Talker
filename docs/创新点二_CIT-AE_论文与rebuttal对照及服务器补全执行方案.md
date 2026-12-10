# 创新点二 CIT-AE：终稿 main_scalar 路线服务器补全执行方案

日期：2026-12-10。审查代码：`E:/2026ACM_MM/备份`。本文件是给服务器 agent 的实施说明；**只生成本文档，不修改本地源码，不安装环境，不启动训练**。服务器沿用现有完整环境。

**实现依据统一为用户指定终稿 main.pdf 的 §3.3、式 (12)–(15)，只实现 main_scalar：五个AU分别卷积 → 各取中心标量 → 拼接为五维向量 → 共享AU编码器。** 下文不提供其他时序编码结构；legacy/mean/filter 仅用于原算法兼容和逐项消融，不是第二条完整实现路线。

## 1. 先给结论：缺的是完整 AU 时序链路，不是再加一个 AU loss

创新点二为 **Channel-Independent Temporal AU Encoder（CIT-AE，通道独立时序 AU 编码器）**，对应主论文 §3.3、式 (11)–(15)。备份已存在五个逐帧 AU 独立 MLP，但没有 AU 时间窗、AU 时序卷积、卷积后共享 AU 表征，以及这些输入在训练/推理中的完整接线。

论文与 rebuttal 的共同要求是：

```text
连续五维 AU 轨迹 [AU1, AU2, AU4, AU6, AU9]
    -> 每个目标帧取对齐的局部时间窗
    -> 各 AU 的时间处理不混入其他 AU 通道
    -> 再拼接通道结果，经过共享 AU 编码器协调
    -> 进入音频/AU/相机 cross-attention
    -> 预测 Gaussian deformation
```

它的作用是抑制 AU 条件短时噪声放大后的形变抖动。**不是音频—AU 时序解耦模块，不负责从音频预测情绪，也不保证任何长视频都不会口型失配。** 不需要为此新增未经论文要求的平滑损失；卷积通过现有训练目标学习。

训练数据和验证数据都使用：

```text
/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new
```

分别读取 `transforms_train.json` / `transforms_val.json`，不能混训练/验证帧构建训练窗口。保留用户原 AU loss=0.1、attention constraint weight=0.001、margin=0.05，以及 JAANet/DISFA、lip/depth fine tuning 设置。创新点一固定在一个已验证的版本，不能一边调 SZ-PAB 一边把效果变化全部归因于 CIT-AE。

## 2. 终稿实现依据与固定合同

### 2.1 用户指定终稿

文件：`E:/2026ACM_MM/latex论文/终稿材料/EmoZone_Talker/EmoZone_Talker/main.pdf`。已核对同目录 `main.tex:562–577` 的实际正文；该节与此前审查正文一致。

- PDF 第 4 页 §3.3 式 (12)：`[a_(t-h),...,a_(t+h-1)]`，偶数长度 `T=2h`。
- 式 (13)–(14)：每 AU 独立 Conv1D，取与中心帧对齐的响应。
- 式 (15)：五通道结果拼接后，进入共享 AU encoder，而不是始终五路互不交流。
- §4.4 / Table 2：CIT-AE 与 SZ-PAB 在同样 AU 输入下消融；配置 C 到 full，AU-Jerk 0.126→0.095、AUE-U 0.152→0.143。这些是论文报告，不能当作本地补全代码的运行结果。

### 2.2 rebuttal.pdf（第 1 页）

- **S4、MZSD Q3**：明确否认“显式 temporal audio–AU disentanglement”，作用是融合前稳定 AU 动态。
- **2kGu Q3**：独立的是时序处理，随后 concatenate + shared AU embedding 支持协调表情；不能把 channel-independent 理解成所有后续网络互不交流。
- **Fdnv Q3、Table 2**：长序列对比必须包含 w/o CIT-AE、fixed moving average、full，并报告平均 Sync、Worst-10% Sync、AUE-U、AU-Jerk。

| rebuttal 长序列结果（仅引用材料数值） | Avg.Sync↑ | Worst-10% Sync↑ | AUE-U↓ | AU-Jerk↓ |
|---|---:|---:|---:|---:|
| w/o CIT-AE | 5.304 | 4.051 | 0.149 | 0.150 |
| 固定滑动平均 | 5.513 | 3.768 | 0.145 | 0.125 |
| full | 5.571 | 4.972 | 0.141 | 0.102 |

这支持检查“平滑与准确性/同步之间的折中”，不支持单独把 jerk 降低当成功。

### 2.3 本轮唯一实现合同

| 环节 | 固定实现 | 与终稿的关系 |
|---|---|---|
| 输入 | `[B,T,5]`，通道顺序AU1/AU2/AU4/AU6/AU9 | 连续AU局部时间窗 |
| 时序卷积 | `Conv1d(5,5,T,groups=5)`，每个AU有独立参数 | 实现式 (13) 的专用Conv1D^(k) |
| 取值 | same长度卷积后取下标T//2，得到`[B,5]` | 中心标量响应，式 (14)–(15) |
| 共享编码 | `Linear(5,128) → ReLU → LayerNorm → Linear(128,64) → ReLU → LayerNorm` | 五维输入进入共享编码；具体hidden/latent维度是工程设定 |
| 接入骨干 | 共享向量适配成5个AU条件槽，保留原9-token接口 | 与当前备份/SZ-PAB兼容的工程接线，终稿未锁定该适配细节 |

终稿未给具体h，本轮固定默认T=8（h=4），作为明确可复现的工程初值，不声称它是终稿指定的唯一超参数。窗口相对帧索引为-4…+3；25 FPS下未来上下文为3帧，即至少120ms等待，不是零延迟因果推理。

保留当前备份的D=64、2 heads及音频骨干，不随本轮切换无关模块。padding、初始化、clip/划分和token适配按后文统一执行；这些实现细节与终稿明确给出的算子顺序分开记录。

## 3. 备份具体缺哪些代码

以下行号对应原始备份；若服务器已按创新点一改过，按函数名定位。

| 缺口 | 现有位置/证据 | 需要补全 |
|---|---|---|
| 五 AU 时间窗 | `scene/talking_dataset_readers.py:621–626` 按单个 frame_id 取值 | 每帧额外保存 `[8,5]` 邻域，真实时间、clip 和划分一致 |
| 窗口携带字段 | `CameraInfo:44`、`scene/cameras.py:18`、`scene/dataset.py:161` 只有中心 AU | CameraInfo→dataset→Camera 透传窗口与源帧ID |
| renderer 输入 | `gaussian_renderer/__init__.py:83–106,175–183` 五路 `[B,1]` | 新模式改送五路 `[B,8,1]`；中心原值仍单独保留 |
| AU 时间卷积 | `scene/deformation.py:135`、`:223–227` 仅 MLP(1,32) | 独立时序卷积、中心取值、共享 AU 编码 |
| 后续协调 | `scene/deformation.py:74–78` 五个独立 MLP | 完整模式增加共享 MLP；只加五路卷积仍未补齐共享表征 |
| 边界与 custom | reader `:965–993` 对齐/补零后依序取帧 | 完整轨迹先对齐再建窗口，原始clip边界不能串接 |
| 参数/权重 | `arguments/__init__.py` 无 CIT-AE 参数；`gaussian_model.py:248` 严格旧权重加载 | 注册 mode/window，保存main_scalar结构配置与新模块权重 |
| 对照/长序列指标 | 有 `compute_au_jerk.py`，无该 rebuttal 的完整验证链 | 无CIT/固定平均/可学习滤波/共享编码消融，Worst-10% Sync、clip-aware jerk |

不要误认已有实现：

- `scene/networks.py::AudioNet/AudioAttNet` 的 Conv1D 处理音频，不处理 AU。
- 配置里的 `time_smoothness_weight` 是既有空间/时间场正则设置，不会自动创建 AU 时间窗。
- JAANet 提取 AU / 训练 AU loss 不等于 AU 时序 encoder。备份 `use_jaanet_preprocess` 才切换输入提取来源；用户 `au_extractor_type=jaanet` 是已有 AU loss 提取器设置，不能据此认定输入轨迹也来自 JAANet。
- `scripts/detect_clip_boundaries.py` 只是已有边界检测辅助脚本，未被 reader 自动用于构窗；其主入口仍有 `/home/ctt/...` 路径，不能原样当本轮自动调用。
- 单纯把 batch 内 AU 排一下送 Conv1D 是错误实现：batch 是随机采样帧，不是连续时间。

## 4. 补全后的数据流、参数和保存边界

```text
同一 source clip 的 AU bank [N,5]，统一归一化一次
  + split 的合法 frame_id 清单 + clip 边界
  -> 每目标帧固定窗口 [T,5]，中心下标 T//2
  -> CameraInfo.au_window -> Camera.au_window
  -> renderer 五路 [B,T,1] -> deformation 合并 [B,T,5]
  -> 五个独立时序卷积，各取中心标量 [B,5]
  -> concat / shared AU encoder -> shared embedding
  -> 五个 AU 条件槽适配器 -> 保持原9个条件槽
  -> 原有SZ-PAB/attention/deformation/render
```

| 部分 | 可学习？ | 如何保存 |
|---|---|---|
| 时间窗索引、padding、clip/split 约束 | 否 | 数据清单、配置、clip边界和散列；不能放进每帧权重 |
| 五通道时间卷积 | 是（moving_average 模式除外） | `deformation.pth` 中的新模块参数 |
| shared AU encoder 和 token 适配器 | 是 | 同一 deformation.pth |
| 验证/feedback | 否 | JSON/Markdown/指标轨迹 |

保留原九槽顺序以兼容创新点一：audio0、AU45/blink1、AU条件槽2–6、camera7、null8。**完整 shared 编码后这五个槽是联合 AU 表征的投影，不再严格是五个独立 AU 的注意力。** 图和日志要写 AU-slot1…5；五槽合计仍可用于 RAAR。

论文式 (15) 是共享 embedding，未给当前备份的9-token映射。本方案用一个共享向量再投影成5槽，是保留既有 SZ-PAB 接口的适配选择。若改成单 AU token 则总共5个token（audio/blink/AU/camera/null），必须同时改 B、RAAR、可视化和权重布局，不能混用创新点一的 `2:7/7/8` 下标；本轮不走此路线。

## 5. 第一步：新增构窗工具（服务器创建，本地不创建）

服务器新建 `utils/au_temporal_windows.py`，完整代码：

```python
import json
from pathlib import Path
import numpy as np

AU_KEYS = ('au1', 'au2', 'au4', 'eye', 'nose')


def resolve_clip_ranges(length, manifest='', allow_single_clip=False):
    if not manifest:
        if not allow_single_clip:
            raise ValueError('Provide verified clip manifest or declare one continuous clip')
        return [(0, length)]
    data = json.loads(Path(manifest).read_text(encoding='utf-8'))
    if int(data['total_frames']) != length:
        raise ValueError('Clip manifest and AU bank length mismatch')
    # 适配已有detect_clip_boundaries.py输出，end_frame为含尾索引。
    return [(int(c['start_frame']), int(c['end_frame']) + 1)
            for c in data['clips']]


def pack_au_bank(features):
    columns = [np.asarray(features[k], dtype=np.float32).reshape(-1) for k in AU_KEYS]
    if len({len(c) for c in columns}) != 1:
        raise ValueError('AU channel lengths differ')
    bank = np.stack(columns, axis=-1)
    if bank.shape[0] == 0 or not np.isfinite(bank).all():
        raise ValueError('AU bank is empty or contains NaN/Inf')
    if bank.min() < -1e-5 or bank.max() > 1.00001:
        raise ValueError('AU bank must be normalized to [0,1] exactly once')
    return bank


def build_split_windows(bank, frame_ids, clip_ranges, window=8):
    """clip_ranges: 原AU bank行号范围[start,end)，必须覆盖整个bank。"""
    bank = np.asarray(bank, dtype=np.float32)
    if bank.ndim != 2 or bank.shape[1] != 5 or not np.isfinite(bank).all():
        raise ValueError('Expected finite AU bank[N,5]')
    if window < 2 or window % 2:
        raise ValueError('Use an even window>=2')
    ids = np.asarray(frame_ids, dtype=np.int64)
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('Split frame IDs must be nonempty and unique')
    if ids.min() < 0 or ids.max() >= len(bank):
        raise ValueError('Split frame ID is outside AU bank')
    clip = np.full(len(bank), -1, dtype=np.int64)
    for i, (start, end) in enumerate(clip_ranges):
        start, end = int(start), int(end)
        if not 0 <= start < end <= len(bank) or (clip[start:end] != -1).any():
            raise ValueError('Invalid/overlapping clip ranges')
        clip[start:end] = i
    if (clip == -1).any():
        raise ValueError('Clip ranges must cover bank without holes')
    # 分割到真实连续run；不能把train/val抽样后的相邻列表元素当相邻帧。
    ordered = np.sort(ids)
    runs, first = [], 0
    for j in range(1, len(ordered)):
        if ordered[j] != ordered[j-1] + 1 or clip[ordered[j]] != clip[ordered[j-1]]:
            runs.append(ordered[first:j])
            first = j
    runs.append(ordered[first:])
    offsets = np.arange(-window//2, window//2, dtype=np.int64)
    windows, provenance, padded, total = {}, {}, 0, 0
    for run in runs:
        low, high = int(run[0]), int(run[-1])
        for t in run:
            wanted = int(t) + offsets
            used = np.clip(wanted, low, high)
            padded += int((used != wanted).sum())
            total += window
            windows[int(t)] = bank[used].copy()
            provenance[int(t)] = used.copy()
    summary = dict(frames=len(ids), runs=len(runs),
                   pad_fraction=float(padded / total),
                   singleton_runs=sum(len(r) == 1 for r in runs))
    return windows, provenance, summary
```

### 5.1 构窗规则必须遵守

1. `T=8` 对目标帧 t 取 `t-4,...,t+3`；中心是数组第4项（0-based），不是第3项。边缘复制最近合法帧，不在缺失处补0制造激活骤降。
2. 普通轨迹按 `frame['img_id']` 对应 AU bank 行；不能用 DataLoader index、Camera.image_name、batch位置或 `aud_id` 替代。`aud_id` 是音频对齐索引。
3. train/val 分别构窗，只允许本划分、同一真实 clip、连续 img_id 的上下文。这样训练窗不读取验证控制轨迹，也不会跨拼接段。验证输入也不从训练段借邻帧。
4. 如果 frames 已有可靠 `clip_id` / 原始素材映射，优先使用。已有 `clip_boundaries.json` 的 end_frame 是含尾索引，适配为 `[start_frame,end_frame+1)`；核对其 frame编号与 bank行号一致。
5. long_new 若是拼接视频，必须用可靠边界表；已有检测脚本只作建议边界，需核对。确认是单个连续视频时可声明 `clip_ranges=[(0,N)]`，但不能为了方便把未知拼接段全部当连续。
6. 输出 summary 和每帧 used索引，验证 center等于原始目标。若 val 是每10帧抽一帧，严格构窗会大面积退化为重复单帧，**不能默默宣称做了有效时序验证**。记录 INSUFFICIENT_CONTEXT；使用 long_new 内真实连续且未参与训练的验证片段，任何重划分都记录新manifest，并对所有基线重训/重评，不能静默改原划分。
7. 本方案不改原始 AU 监督目标。渲染帧的 AU loss 仍对齐中心帧原始目标，不能用滤波后的输出当 GT，从而通过改变目标人为降低误差。

8. 备份 reader 末尾 `if not eval: train_cam_infos.extend(test_cam_infos)` 会把验证帧合并进训练。因此本轮必须明确 `eval=True`，并在启动日志核对train/val源帧ID不重叠；不是只在报告里写两个split名字。构窗bank可以由同一完整CSV读取，但train实际used索引不能落到val。
9. 原 `normalize_au_values()` 的自动尺度推断会把最大值<=1.2的输入当归一化值。构窗前核对实际AU来源/单位，OpenFace 0–5与JAANet 0–1不能混用；pack_au_bank只检查范围，无法识别“弱0–5强度被当作0–1”。本轮保持与T0相同的明确单位协议，若修正原尺度错误，先对所有基线同步修正并另记实验，不悄悄把归一化变化算作CIT收益。

## 6. 第二步：reader / Camera / renderer 全链路传窗口

### 6.1 reader 构窗与 CameraInfo

`scene/talking_dataset_readers.py::CameraInfo` 的默认字段末尾（已有 aud_id=0 后）新增：

```python
au_window: np.ndarray = None
au_source_frame_id: int = -1
```

在 `readCamerasFromTracksTransforms()` 中，已读出 `frames=contents['frames']` 后，且五AU数组已是归一化bank时构造窗口。需要从经过核对的边界表得到 clip_ranges，完整接线如下：

```python
from utils.au_temporal_windows import pack_au_bank, build_split_windows, resolve_clip_ranges

temporal_mode = getattr(args, 'au_temporal_mode', 'legacy')
au_windows = None
if temporal_mode != 'legacy':
    bank = pack_au_bank(au_features)
    manifest = getattr(args, ('custom_au_clip_manifest' if use_custom_au
                              else 'au_clip_manifest'), '')
    resolved_clip_ranges = resolve_clip_ranges(
        len(bank), manifest, getattr(args, 'au_allow_single_clip', False))
    source_ids = (list(range(len(frames))) if use_custom_au
                  else [int(f['img_id']) for f in frames])
    au_windows, provenance, summary = build_split_windows(
        bank, source_ids, resolved_clip_ranges,
        window=getattr(args, 'au_window_size', 8))
    print('[CIT-AE] split/window summary:', transformsfile, summary, flush=True)
```

在相同函数 `cam_infos.append(CameraInfo(...))` 中新增：

```python
au_window=(au_windows[frame_id] if au_windows is not None else None),
au_source_frame_id=int(frame_id),
```

`frame_id` 沿用原 `idx if use_custom_au else frame['img_id']`。legacy 模式完整保留原单帧流程，不触发新分段/单位检查。T=8窗口必须检查五AU都已开启且bank中列真实存在；不能把缺列自动填0称为完整控制。

**clip参数落地：**在 ModelParams 注册 `self.au_clip_manifest=''`，配置给出 `data/MEAD_long_new/clip_boundaries.json`（服务器核对后可用绝对路径）。使用现有JSON的 `clips` 列表提取 start/end，覆盖范围必须等于bank长度；custom另用 `self.custom_au_clip_manifest=''`，不能沿用参考视频的clip边界。单连续源使用显式配置 `self.au_allow_single_clip=False`，确认后才设True；缺manifest且False报清晰错误。不要自动运行含旧硬编码路径的检测脚本。

### 6.2 Camera 和 dataset

`scene/cameras.py::Camera.__init__()` 在签名末尾追加 `au_window=None, au_source_frame_id=-1`，保存两个属性。`scene/dataset.py:161` 创建 Camera 时追加：

```python
au_window=getattr(caminfo, 'au_window', None),
au_source_frame_id=getattr(caminfo, 'au_source_frame_id', -1),
```

原 `au_au1_f/.../au_nose_f` 保留中心原值，AU45仍原独立路径。不要拿au_window替换原中心监督字段。窗口是CPU NumPy数组，DataLoader随机采样不改变它代表的真实时间。

### 6.3 renderer

在 `render_from_batch()` 的每相机循环中，将原五路 append代码整体放入legacy分支；新分支示例：

```python
mode = getattr(pc._deformation.deformation_net.args, 'au_temporal_mode', 'legacy')
if mode == 'legacy':
    # 原来五个 AU 的 append 代码原样保留。
    pass
else:
    window = getattr(viewpoint_camera, 'au_window', None)
    expected = getattr(pc._deformation.deformation_net.args, 'au_window_size', 8)
    if window is None or np.asarray(window).shape != (expected, 5):
        raise ValueError('CIT-AE requires a frame-aligned AU window[T,5]')
    tensor = torch.as_tensor(window, dtype=means3D.dtype, device=means3D.device)
    targets = (au_au1_features, au_au2_features, au_au4_features,
               au_eye_features, au_nose_features)
    for j, destination in enumerate(targets):
        destination.append(tensor[:, j:j+1].unsqueeze(0))  # [1,T,1]
```

这里 pass 是原五段代码的替换位置，不可真的删掉原逻辑只留pass。后面原 `torch.cat(...,dim=0)` 自动得到 `[B,T,1]`；原 deformation 的五个参数名和外层forward签名可以保持不变。不需要给整条调用链再追加新参数，但必须改内部编码分支，防止 `au_encoding()` 把时间维截成 `value[:,0:1]`。

### 6.4 自定义音频/自定义 AU 推理

reader 现有 custom 分支在建窗前先决定最终渲染帧数 N；AU必须提供N行或明确记录的重采样/末帧延拓规则。默认严格长度匹配，别在不知情时用补零制造时序伪噪声。五AU数组最终统一为 `[N,1]`，现有 `np.pad(v,(0,pad_len))` 对二维数组会同时填充两个轴，不得继续用于新模式的二维bank补帧。

custom轨迹按渲染帧 `idx` 构窗，不按循环参考相机的 img_id；相机可循环，AU时间不能随相机回卷。一次性对完整用户控制轨迹建窗后再分batch；不同batch大小、最后一个不足整batch必须输出相同条件。无custom AU而复用参考轨迹时，记录真正使用的帧映射，不猜索引。

## 7. 第三步：新增可训练时序与共享编码模块

服务器新建 `scene/au_temporal.py`，完整代码如下。输入 `[B,T,5]`，滤波得到五个中心标量，再编码为共享向量并适配成五AU槽。**不对单个中心标量做LayerNorm(1)**，否则会把信号抹成常数；归一化只作用于共享MLP的多维隐藏/输出向量。

```python
import torch
from torch import nn
from torch.nn import functional as F


class TemporalAUEncoder(nn.Module):
    architecture = 'main_scalar'

    def __init__(self, window=8, d_model=64,
                 mode='shared', hidden=128, shared_dim=64):
        super().__init__()
        if window < 2 or window % 2:
            raise ValueError('window must be even and >=2')
        if mode not in ('mean', 'filter', 'shared'):
            raise ValueError('Unknown temporal mode')
        self.window, self.mode = window, mode
        if mode != 'mean':
            self.temporal = nn.Conv1d(5, 5, window, groups=5, bias=True)
            self.reset_temporal_identity()
        if mode == 'shared':
            self.shared_encoder = nn.Sequential(
                nn.Linear(5, hidden), nn.ReLU(), nn.LayerNorm(hidden),
                nn.Linear(hidden, shared_dim), nn.ReLU(), nn.LayerNorm(shared_dim))
            # 共享表征接回既有9-token接口；是适配器，不声称5个槽仍逐个解剖独立。
            self.token_adapter = nn.Linear(shared_dim, 5 * d_model)
            self.d_model = d_model

    @torch.no_grad()
    def reset_temporal_identity(self):
        if self.mode == 'mean':
            return
        self.temporal.weight.zero_()
        self.temporal.bias.zero_()
        self.temporal.weight[:, 0, self.window // 2] = 1.0

    def features(self, window):
        if window.ndim != 3 or window.shape[1:] != (self.window, 5):
            raise ValueError('Expected AU window[B,T,5] with configured T')
        if self.mode == 'mean':
            return window.mean(dim=1)
        x = window.transpose(1, 2)  # [B,5,T]
        # same长度卷积后取中心。偶数核padding左T//2、右T//2-1。
        left = self.window // 2
        h = self.temporal(F.pad(x, (left, self.window - 1 - left),
                               mode='replicate'))
        return h[:, :, self.window // 2]  # [B,5]

    def forward(self, window):
        if self.mode != 'shared':
            raise RuntimeError('Use features() for mean/filter ablations')
        filtered = self.features(window)
        shared = self.shared_encoder(filtered)
        slots = self.token_adapter(shared).reshape(window.shape[0], 5, self.d_model)
        return slots, shared, filtered
```

正文路线的时序独立性由 `groups=5` 保证，每个AU有自己的8个卷积系数；时间卷积阶段没有跨AU混合。默认时间滤波为单位脉冲初始化，第一步输出中心原值；**之后权重可学习，不承诺必然形成低通滤波器**。shared MLP初始是新随机映射，因此完整shared模式初始不等价于旧MLP；只在filter模式验证等价起点。

`groups=5` 不可改成1，否则会在时间算子内混合五个AU。五个AU各自拥有卷积参数；后续共享的是处理五维拼接向量的MLP，不是这五套时间卷积权重。共享编码器输出64维是联合向量，不是每AU滤波输出64维。

## 8. 第四步：deformation 接线，保留原算法分支

### 8.1 参数注册

`ModelHiddenParams.__init__()` 的 super之前新增：

```python
self.au_temporal_mode = 'legacy'
self.au_window_size = 8
self.au_temporal_hidden = 128
self.au_shared_dim = 64
```

数据reader也需要 window/mode：服务器必须把合并后的完整args传到 `Scene(...,full_args=args)`；只在hidden组注册但reader拿到删减的ModelParams对象，会导致Camera没窗口。ModelParams中另注册 §6 的clip_manifest、custom_manifest、allow_single_clip，不在两个组重复注册同一个CLI选项。

`Deformation.__init__()` 中在原编码器之后增加：

```python
from scene.au_temporal import TemporalAUEncoder

mode = getattr(args, 'au_temporal_mode', 'legacy')
if mode not in ('legacy', 'mean', 'filter', 'shared'):
    raise ValueError('Invalid au_temporal_mode')
self.au_temporal = None
if mode != 'legacy':
    self.au_temporal = TemporalAUEncoder(
        window=args.au_window_size, d_model=args.d_model,
        mode=mode,
        hidden=args.au_temporal_hidden, shared_dim=args.au_shared_dim)
```

### 8.2 batch 编码替换位置

在 `attention_query_audio_batch()` 的 `enc_eye` 后，用如下逻辑替换原五路AU编码与对应投影；audio、blink、camera的编码投影照旧，避免重复投影。`values` 沿用五个现有参数：

```python
values = (au_au1_features, au_au2_features, au_au4_features,
          au_eye_features, au_nose_features)
mode = getattr(self.args, 'au_temporal_mode', 'legacy')
if mode == 'legacy':
    center_values = values  # 五个[B,1]；原分支行为不变。
    slots = None
else:
    if any(v is None or v.ndim != 3 or v.shape[-1] != 1 for v in values):
        raise ValueError('Temporal AU arguments must each have shape[B,T,1]')
    window = torch.cat(values, dim=-1)  # [B,T,5]
    if mode == 'shared':
        slots, shared, filtered = self.au_temporal(window)
        self.au_temporal_debug = dict(
            center=window[:, window.shape[1]//2].detach(),
            features=filtered.detach(), shared=shared.detach())
    else:
        filtered = self.au_temporal.features(window)  # [B,5]
        center_values = tuple(filtered[:, j:j+1] for j in range(5))
        slots = None
if mode != 'shared':
    types = ('au1', 'au2', 'au4', 'eye', 'nose')
    encoded = [self.au_encoding(v, batch_size=B, au_type=t)
               for v, t in zip(center_values, types)]
    if self.args.d_model != 32:
        projections = (self.au_au1_mlp, self.au_au2_mlp, self.au_au4_mlp,
                       self.au_eye_mlp, self.au_nose_mlp)
        encoded = [p(v) for p, v in zip(projections, encoded)]
    slots = torch.stack(encoded, dim=1)  # [B,5,D]
enc_au1, enc_au2, enc_au4, enc_eye_group, enc_nose = slots.split(1, dim=1)
```

然后原 `enc_source=torch.cat([...])` 保留。原来 `if d_model !=32` 中的五个 AU 投影删除/移走，因为上面已在legacy/mean/filter分支完成，而shared槽已经是D维。**audio_mlp、eye_mlp 的投影保留。** 这一步错了会重复投影或维度报错。

新模块名不含grid，现有 `get_mlp_parameters()` 可纳入optimizer；shared模式的旧五AU MLP不再走forward，可冻结/从优化器排除，但保留模块字段方便旧权重和legacy分支，不强求删除旧参数。

旧的非batch `attention_query_audio()` 是8token且有不同逻辑。本轮正式训练/渲染均使用batch路径，包括batch=1；新模式若落入旧函数，应明确报错提示使用batch入口。不要让它悄悄使用逐帧AU而宣称支持CIT-AE。

## 9. 第五步：初始化、权重和推理一致性

`deform_network.__init__()` 原 `self.apply(initialize_weights)` 会重新初始化新增 Linear，属于统一初始化流程；不要在load checkpoint之后再执行 reset。建议在该apply之后、模型新建阶段，对main_scalar新模块调用一次 `reset_temporal_identity()`，然后再正常进入训练或checkpoint加载。

新增的 temporal/shared/token_adapter 参数自动进入 `deformation.pth`。同时保存 `au_temporal_config.json`，内容至少：architecture固定为main_scalar、mode、window、channel顺序、padding/center、hidden/shared_dim、token布局、AU单位、clip/split manifest散列。推理以checkpoint对应配置为准；新checkpoint严格加载，不能用训练shared、推理legacy的配置。

legacy模式条件下不实例化新模块，因此没有新增state_dict键，原checkpoint可以继续严格加载。加载旧权重初始化新模式时只允许缺少预期的 `deformation_net.au_temporal.*` 键；若创新点一已迁移，再把允许集合与其bias键合并。任何非预期缺键、多键、同名shape不符都报错。不无条件strict=False。

训练输入构窗与推理构窗规则必须一致；不能训练用未来帧、推理用纯过去帧而不重新训练/评估。8帧窗是离线/有lookahead接口，不额外宣称在线零延迟。

## 10. 第六步：服务器配置与训练命令

先使用创新点一文档中已验证的固定参数配置；若尚未完成创新点一，就在现有64_dim_1配置中固化用户原来的开关/权重，暂不启用未验证SZ-PAB。两种基础方案选定一种后，所有CIT实验保持一致。

服务器新建 `arguments/cit_ae_64_dim_1.py`。以下假定创新点一的 `sz_pab_64_dim_1.py` 已在服务器落实；本地未创建这些配置文件：

```python
from pathlib import Path
import runpy

base = runpy.run_path(str(Path(__file__).with_name('sz_pab_64_dim_1.py')))
ModelHiddenParams = dict(base['ModelHiddenParams'])
OptimizationParams = dict(base['OptimizationParams'])
ModelParams = dict(base['ModelParams'])
TrainingParams = dict(base['TrainingParams'])
ModelHiddenParams.update(
    au_temporal_mode='shared',
    au_window_size=8,
    au_temporal_hidden=128,
    au_shared_dim=64,
)
ModelParams.update(
    eval=True,
    au_clip_manifest=(
        '/data/CTT/GaussianTalker_AU_loss--_att_constraint/data/'
        'MEAD_long_new/clip_boundaries.json'),
    custom_au_clip_manifest='',
    au_allow_single_clip=False,
)
```

clip清单必须服务器核对真实路径/内容，不默认该文件已经存在。训练/验证还是long_new同一root的两个划分，不另换视频、不把验证加入训练。

完成 §11 验证后，完整候选的命令：

```bash
cd /data/CTT/GaussianTalker_AU_loss--_att_constraint
python -u train.py \
  -s /data/CTT/GaussianTalker_AU_loss--_att_constraint/data/MEAD_long_new \
  --model_path /data/CTT/GaussianTalker_AU_loss--_att_constraint/output/cit_ae_shared/MEAD_long_new \
  --configs arguments/cit_ae_64_dim_1.py \
  --port 6026 \
  > train_log_MEAD_long_new_cit_ae_shared.txt 2>&1
```

这个命令只启动一个完整候选，不自动跑全部消融或搜索最优参数。CPU/GPU环境和数据准备沿用现有服务器流程，不在本轮重建。

## 11. 工程验收：先证明接线与时间轴正确

### 11.1 必须覆盖的数值检查

服务器完成代码后新增 `tests/test_cit_ae.py`，用标准库unittest或已有框架；模型低层文件按路径import，避免只测模块时加载整个Scene。至少包含：

| 检查 | 验收内容 |
|---|---|
| 中心对齐 | 递增轨迹t的window第4项必须等于原中心AU；手算t-4…t+3 |
| clip边界 | 一段全0后一段全1，窗口不能跨真实cut |
| split边界 | train窗口used索引集合与val ID集合交集为空；val亦然 |
| sparse split | 跳帧val不被当作连续，输出正确pad/run统计与INSUFFICIENT_CONTEXT |
| 单位脉冲初始化 | main_scalar filter初始输出严格等于窗口中心 |
| 通道独立性 | 改AU1只改变卷积输出的AU1通道；检查其他4维不变 |
| 后共享性 | shared encoder确实接收全部通道、参数有梯度；不是五个独立MLP冒充 |
| 时间依赖性 | 手动设置邻帧卷积tap非零，中心AU相同但邻域不同，filtered输出不同 |
| batch独立性 | 随机打乱batch再还原顺序结果一致；batch=1/8/尾batch一致 |
| padding与长度 | 第一/最后帧、短clip、长度1/2都有限且中心正确 |
| 推理复用 | custom帧idx不随参考相机循环回卷；不同render batch不会重置窗口 |
| gradient | 对非平凡loss backward，temporal和shared/token_adapter均有有限梯度且optimizer更新 |
| identity兼容 | legacy同checkpoint输出匹配；filter单位核、相同旧权重匹配初始legacy输出 |
| 保存恢复 | 同结构新权重strict往返输出一致；architecture不是main_scalar或window不匹配时拒绝加载 |

main_scalar的identity初始化邻帧tap为0，所以初始输出不依赖邻域是设计行为，不是“没有时序模块”；时间依赖测试要显式设邻tap。shared模式有新共享网络，不能要求它初始等于旧五路MLP。

### 11.2 可直接执行的最小验证命令

服务器创建两个核心模块后执行：

```bash
python - <<'PY'
import importlib.util
from pathlib import Path
import numpy as np
import torch
from utils.au_temporal_windows import build_split_windows

spec = importlib.util.spec_from_file_location('cit_ae_core', Path('scene/au_temporal.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
Encoder = module.TemporalAUEncoder

bank = np.arange(60, dtype=np.float32).reshape(12, 5) / 60
windows, used, summary = build_split_windows(bank, list(range(6)), [(0,6),(6,12)], 8)
assert np.array_equal(windows[3][4], bank[3])
assert used[5].max() == 5
assert set(np.concatenate(list(used.values()))).isdisjoint(set(range(6,12)))
x = torch.from_numpy(np.stack([windows[2], windows[3]]))
f = Encoder(mode='filter')
assert torch.allclose(f.features(x), x[:,4], atol=1e-6)
with torch.no_grad():
    f.temporal.weight[:,0,3] = 0.25
changed = x.clone()
changed[:,3,0] += 0.5
a, b = f.features(x), f.features(changed)
assert not torch.allclose(a[:,0], b[:,0])
assert torch.allclose(a[:,1:], b[:,1:])
full = Encoder(mode='shared')
slots, shared, features = full(x)
assert slots.shape == (2,5,64)
assert shared.shape == (2,64)
weights = torch.randn_like(slots)
(slots * weights).sum().backward()
for name, p in full.named_parameters():
    assert p.grad is not None and torch.isfinite(p.grad).all(), name
perm = torch.tensor([1,0])
assert torch.allclose(full(x[perm])[0][perm], slots, atol=1e-6)
assert full.architecture == 'main_scalar'
assert features.shape == (2,5)
print('CIT-AE window/center/split/independence/shared/gradient: PASS')
PY
```

再运行语法检查和项目真实fine batch；不能把本段CPU核心通过当作整个训练链路通过。

```bash
python -m py_compile utils/au_temporal_windows.py scene/au_temporal.py scene/talking_dataset_readers.py scene/dataset.py scene/cameras.py scene/deformation.py gaussian_renderer/__init__.py arguments/__init__.py arguments/cit_ae_64_dim_1.py
```

## 12. 实验与退化反馈：不能只看更平滑

### 12.1 保留原版，按阶段验证

保留服务器执行前的源文件/配置/权重快照；独立输出，不覆盖原实验。沿用创新点一文档的snapshot和反馈流程。建议实验顺序：

| 变体 | mode | 作用 |
|---|---|---|
| T0 | legacy | 原逐帧五MLP；固定创新点一设置 |
| T1 | mean | 每AU同8帧固定平均→原MLP，对应rebuttal比较方向 |
| T2 | filter | 独立可学习Conv→原MLP，隔离时序滤波 |
| T3 | shared | 唯一完整main_scalar方案，Conv→中心标量→共享编码→5槽 |
| T3-center（建议对照） | shared | 把temporal固定为单位核并冻结，只测共享编码结构贡献 |

T1/T2 不是论文完整CIT-AE，因为它们没有后续共享编码；T3是共享表征接回原token布局的补全版本。T3-center用于避免把共享结构变化的收益全称为时序收益。

相同训练预算/初始化协议/种子/检测器；每组从同一协议训练，不把T2训练完再拿来初始化T3并与从头训练T2混比。模块只在dynamic/fine发挥作用；实际训练循环是否coarse 7999后还有多少fine步，服务器从日志确认，不擅自修改现有训练预算。

默认先用8帧；需要调参时一次改一个window（4/8/12），与各自相同长度moving average比较，重新训练和评估。它不是保证全局最优的自动搜索；如果没有预算，不无限扩实验。

T0/T1/T2只改配置 `au_temporal_mode`，分别为legacy/mean/filter，其他设置固定；T3为§10配置。T3-center需要在创建模型后、optimizer构建前，对 `dn.au_temporal.temporal` 设 `requires_grad_(False)` 并保持单位脉冲，单独记录该冻结策略；不要在每次forward用no_grad冻结整个shared网络。

### 12.2 长序列评估与 Worst-10% Sync

rebuttal Table2关注完整未裁短视频中局部失配。必须从long_new选择真实连续的验证片段，不把稀疏验证帧按列表拼成伪连续视频。固定评估manifest保存源帧ID、clip、音频区间、FPS、窗口/stride和检测器版本，T0/T1/T2/T3使用同一份。

已有 `scripts/eval_metrics.py::compute_sync()` 只返回整段的 Sync_E/Sync_C，并在距离矩阵按时间聚合后取最小距离；**没有导出逐时间局部 Sync，也没有 Worst-10% 聚合**。已有 `utils/sync_loss.py` 有用同一帧重复凑5帧的训练近似，这不能拿来作为长序列评估。

服务器新增 `scripts/eval_cit_ae_long_sequence.py` 或在独立评估包装实现：

1. 对相同连续验证clip按固定视频/音频区间裁窗。工程默认2秒=50帧、stride=25帧；必须保持所有变体一致，不能分别选择有利窗口。这个窗口大小是评估选择，不是rebuttal明确提供的原协议。
2. 每窗保持真实连续帧、正确音视频时间起点，不跨clip cut、不缺帧；末尾不足窗统一跳过并记录覆盖率。
3. 用同一SyncNet、裁脸策略、vshift和音频对齐规则取得每窗confidence；不为不同模型手动找最佳AV偏移。若沿用现有内部偏移搜索，则所有变体同一设置并记录得到的offset/边界命中，避免把重对齐掩盖的失配说成消失。
4. 对有效窗口分数 `s[0:M]`，`Avg.Sync=mean(s)`；`Worst10=mean(sort(s)[:ceil(0.1*M)])`。不是单个第10百分位值，也不是从一个整段Sync数硬算。
5. 某些窗失败时保存失败ID与原因；覆盖率不同不得直接挑剩余好窗比较。使用所有变体共同有效窗口，同时完整报告失败率；全部失败或窗口过少报告INCOMPLETE。重叠窗口不是独立统计样本。

终稿/rebuttal未交代全部局部Sync聚合细节，因此该窗口协议单独命名 `windowed_sync_2s_stride1s_v1`，不能声称已逐位复现4.972等数值。

### 12.3 jerk 指标：使用二阶差分，正确处理片段边界

终稿将AU-Jerk描述为二阶时间差分幅值。本轮沿用现有 `scripts/compute_au_jerk.py:75` 的 `AU_Jerk_L2`（每时刻五维二阶差分向量L2范数的均值），固定通道顺序、0–1单位及25FPS，并明确记录该实现口径。终稿未锁定向量范数细节，不把协议命名相同当作论文数值可直接复现的证据。

下列clip-aware汇总函数可放进服务器评估包装：只计算每个真实连续片段内部的三帧二阶差分，再按有效三元组数量加权，不能跨cut、跨缺失帧或按随机batch计算。输入是**渲染视频经固定检测器得到**的五AU曲线，不是卷积输出、不是只测输入控制CSV：

```python
import numpy as np


def clip_aware_au_jerk(clips):
    total, count = 0.0, 0
    per_clip = []
    for au in clips:
        au = np.asarray(au, dtype=np.float64)
        if au.ndim != 2 or au.shape[1] != 5 or not np.isfinite(au).all():
            raise ValueError('Expected finite detected AU[T,5] per true clip')
        if len(au) < 3:
            per_clip.append(None)
            continue
        if au.min() < -1e-5 or au.max() > 1.00001:
            raise ValueError('Detected AU must use the fixed [0,1] unit')
        d2 = au[2:] - 2*au[1:-1] + au[:-2]
        terms = np.linalg.norm(d2, axis=1)
        total += float(terms.sum())
        count += int(terms.size)
        per_clip.append(float(terms.mean()))
    return dict(AU_Jerk_L2=(total/count if count else None),
                valid_triplets=count, per_clip=per_clip)
```

该实现不做额外的通道标准化或速度归一化，保持所有变体相同指标定义。检测失败后不能直接删行并把两侧帧拼起来：先在缺帧处切段。静态不动也能得到很低jerk，必须同时报告AU目标误差、动态响应幅度和局部同步。

### 12.4 噪声/强转折测试

固定正常AU轨迹、注入噪声种子/幅度；仅在输入控制中加噪声，目标仍为未加噪声轨迹。保存例如0/0.02/0.05（0–1单位）三档结果与clip边界，不能每次重新抽噪声。噪声抑制、目标跟踪误差、响应延迟/幅度同时看；不要把终稿报告的61%降幅当作本轮必达门槛。

添加阶跃、渐变、冲突AU组合（尤其AU1/AU2与AU6）；检查滤波是否延迟/削平用户明确编辑的真实动作。CIT-AE是可学习局部建模，不等于要求所有高频表情都被抹除。

### 12.5 给用户的退化反馈

复用创新点一文档 §13 的 `feedback.json/.md`，但此次新meta必须包括：architecture固定为main_scalar、temporal_mode、window、clip_manifest hash、split hash、token_layout、clip-aware L2 jerk定义。**配置差异作为对照标签记录，不拿“mode不同”判不可比；输入manifest、种子、iteration、stage、指标定义必须一致。**

新增必需字段：`AU_Jerk_L2`、`Worst10_Sync`、`Avg_Windowed_Sync`、`AUE_Control5`（五个可编辑AU的MAE）；AUE-U按已有评估组另报，不能把Control5直接改名AUE-U。保留PSNR/LPIPS/LSE_D以及逐AU误差。原反馈脚本的AU_Jerk槽可映射同一L2结果，必须在units_id中锁定相同版本。

预警策略：相同预算的T0基线中，Control5 MAE增量>max(0.005,5%)、Worst10_Sync下降>0.2、LPIPS增量>max(0.005,5%)、PSNR降低>0.3dB，任何一项触发即报告；jerk上升>10%也提示，但下降不能抵消准确性/同步退化。阈值是工程预警，实验前固定，不代表显著性。

报告必须包含：哪个变体/哪个checkpoint、哪个clip/时间段、哪些指标变差、变化幅度、是否上下文不足/窗口对齐问题、建议回退到哪一步。一次预警待复查；连续两个匹配fine checkpoint退化则建议保留T0/前一步，不自动覆盖模型或改参数。当前对话不会自动收到服务器日志；服务器agent执行后把报告交给用户。

如果创新点一的反馈脚本已经按其文档创建，在服务器再新建以下独立包装 `scripts/check_cit_ae_regression.py`，复用其JSON/Markdown输出和返回码，不改旧实验的规则。评估包装把上述新增指标写入同格式的metrics字典；base_model_protocol、split_manifest_hash、clip_manifest_hash、temporal_metric_protocol两边必须一致（base_model_protocol包含固定的SZ-PAB版本），变体自身的mode作为附加标签而非相等性检查项。所有新模块的architecture记录为main_scalar。

```python
import importlib.util
from pathlib import Path

path = Path(__file__).with_name('check_sz_pab_regression.py')
spec = importlib.util.spec_from_file_location('cit_feedback_base', path)
feedback = importlib.util.module_from_spec(spec)
spec.loader.exec_module(feedback)
feedback.RULES.update({
    'AUE_Control5': (1, 0.005, 0.05),
    'AU_Jerk_L2': (1, 0.0001, 0.10),
    'Worst10_Sync': (-1, 0.2, 0.0),
    'Avg_Windowed_Sync': (-1, 0.2, 0.0),
})
feedback.REQUIRED = feedback.REQUIRED | {
    'AUE_Control5', 'AU_Jerk_L2', 'Worst10_Sync', 'Avg_Windowed_Sync'}
feedback.META_KEYS = feedback.META_KEYS + (
    'base_model_protocol', 'split_manifest_hash', 'clip_manifest_hash',
    'temporal_metric_protocol')
if __name__ == '__main__':
    raise SystemExit(feedback.main())
```

验证每个候选与T0、前一步时各运行一次：

```bash
python scripts/check_cit_ae_regression.py \
  --baseline results/MEAD_long_new/10000/T0_metrics.json \
  --candidate results/MEAD_long_new/10000/T3_metrics.json \
  --output_dir results/MEAD_long_new/10000/CIT_AE_feedback_T3
```

路径为服务器评估包装待生成的真实结果位置；先完成指标计算，不拿空JSON调用后称通过。标准输入/输出单位和数据源沿用创新点一的固定long_new协议。没有落地原反馈脚本时，先按创新点一文档§13创建它；这里只复用工程工具，不强制更换SZ-PAB模型算法。

如果T1/T2变差，先查窗口中心、split/clip、尺度和真实转折抑制；T2优于T1但T3差，重点检查共享编码与9槽适配，使用T3-center区分共享结构与时序滤波的影响。回退完整旧版需要原代码+原配置+原权重；切legacy不能让训练后的新模型等价于旧模型。

## 13. 最终交付与验收边界

服务器agent按本文完成后交付：

- [ ] 源码diff、唯一main_scalar结构标识及legacy/mean/filter/shared模式记录；
- [ ] 数据manifest、clip/run/padding统计、中心对齐和无跨split索引证据；
- [ ] reader→Camera→renderer→deformation实际输入形状与梯度日志；
- [ ] 新权重、结构配置、原算法回退配置；
- [ ] T0/T1/T2/T3结果，预算允许再做T3-center；
- [ ] 长序列平均/最差10%同步、AU误差、clip-aware L2 jerk、画质及失败窗口；
- [ ] 变差的反馈JSON/Markdown及回退建议，不能只交最好视频。

**本地审查已经确认缺少时序主链路；没有训练证明补全后效果一定更好。** 已检查文档代码语法，并用合成指标验证反馈包装的退化/缺失/不可比处理；本地未执行torch卷积数值测试、GPU训练或真实长视频评估，§11数值命令留给服务器执行。模块数值正确和完整训练有效必须分开验收。不要改用户原始数据、原baseline输出或无关模型模块来让实验“通过”。

材料锁定：用户指定终稿main.pdf SHA256 `A1C36BCD489F306CD5314D0F5E84C152639FFC2B7BDF9E91613F34EDE735477F`；rebuttal.pdf SHA256 `1AEE66523091591EFF35EBCB8B491A47D23713426497175DF7B182555246E6D9`；备份 deformation.py SHA256 `93A70EFD5ABAAB7640B84C6D55835AF5C69617C042C7FAD44677747395451901`；备份 talking_dataset_readers.py SHA256 `2139E97ADB99E857F1FFC28453464C2B2AD2FAC160322BAE3357AA0E6237E93F`。本目录未包含根train.py，但用户提供的服务器命令确认存在，本文按服务器现有训练器接线，不把本地缺入口视为阻塞条件。
