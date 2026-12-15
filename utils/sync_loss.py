"""
同步损失（Sync Loss）模块

复用 eval_metrics 中的 SyncNet 环境（syncnet_python + syncnet_v2.model），
计算 L_sync = ||S_I(Î) - S_A(A)||_2^2，用于训练时显式约束音视频对齐。
"""

import os
import sys
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# 复用 eval_metrics 的 SyncNet 加载逻辑
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
_scripts_dir = os.path.join(_project_root, "scripts")
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

_SYNCNET_INSTANCE = None
_SYNCNET_LOAD_ERROR = None


def _resolve_syncnet_model(model_path: Optional[str]) -> Optional[str]:
    """与 eval_metrics 一致的模型路径解析"""
    if model_path and os.path.isfile(model_path):
        return model_path
    candidates = []
    if os.environ.get("SYNCNET_PYTHON_DIR"):
        candidates.append(os.path.join(os.environ["SYNCNET_PYTHON_DIR"], "data", "syncnet_v2.model"))
    candidates.extend([
        os.path.join(_project_root, "syncnet_python", "data", "syncnet_v2.model"),
        os.path.join(os.path.dirname(_project_root), "syncnet_python", "data", "syncnet_v2.model"),
    ])
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def load_syncnet(model_path: Optional[str] = None) -> Optional[object]:
    """
    加载 SyncNet（复用 syncnet_python 与 syncnet_v2.model）。
    返回 SyncNetInstance 或 None（加载失败时）。
    """
    global _SYNCNET_INSTANCE, _SYNCNET_LOAD_ERROR
    if _SYNCNET_INSTANCE is not None:
        return _SYNCNET_INSTANCE
    if not torch.cuda.is_available():
        _SYNCNET_LOAD_ERROR = "CUDA 不可用"
        return None
    resolved = _resolve_syncnet_model(model_path)
    if not resolved:
        _SYNCNET_LOAD_ERROR = "未找到 syncnet_v2.model"
        return None
    try:
        _syncnet_candidates = []
        if os.environ.get("SYNCNET_PYTHON_DIR"):
            _syncnet_candidates.append(os.environ["SYNCNET_PYTHON_DIR"])
        _syncnet_candidates.extend([
            os.path.join(_project_root, "syncnet_python"),
            os.path.join(os.path.dirname(_project_root), "syncnet_python"),
        ])
        _syncnet_root = None
        for p in _syncnet_candidates:
            if os.path.isdir(p):
                _syncnet_root = p
                break
        if not _syncnet_root or _syncnet_root not in sys.path:
            sys.path.insert(0, _syncnet_root)
        from SyncNetInstance import SyncNetInstance
        s = SyncNetInstance()
        s.loadParameters(resolved)
        s.eval()
        for p in s.parameters():
            p.requires_grad = False
        _SYNCNET_INSTANCE = s
        return s
    except Exception as e:
        _SYNCNET_LOAD_ERROR = str(e)
        return None


def _extract_mfcc_from_wav(wav_path: str, sample_rate: int = 16000) -> Optional[np.ndarray]:
    """从 wav 提取 MFCC，返回 (13, T)"""
    try:
        from scipy.io import wavfile
        import python_speech_features
    except ImportError:
        return None
    if not os.path.isfile(wav_path):
        return None
    sr, audio = wavfile.read(wav_path)
    if audio.dtype != np.int16:
        audio = (audio * 32767).astype(np.int16) if audio.dtype == np.float else audio
    mfcc = python_speech_features.mfcc(audio, sr, winlen=0.025, winstep=0.01, numcep=13)
    return mfcc.T  # (13, T)


def _get_mfcc_window(mfcc: np.ndarray, frame_id: int, fps: int = 25, win_size: int = 20) -> Optional[np.ndarray]:
    """
    按帧索引取 MFCC 窗口。SyncNet 使用 vframe*4 到 vframe*4+20。
    frame_id 为全局帧索引，25fps 下每帧约 4 个 mfcc 帧（10ms step）。
    返回 (1, 1, 13, 20) 用于 forward_aud。
    """
    start = frame_id * 4
    end = start + win_size
    if start < 0 or end > mfcc.shape[1]:
        return None
    seg = mfcc[:, start:end]  # (13, 20)
    return np.expand_dims(np.expand_dims(seg, 0), 0).astype(np.float32)  # (1, 1, 13, 20)


def _crop_face_from_image(
    image: torch.Tensor,
    face_rect: Optional[list],
    target_size: int = 224,
) -> torch.Tensor:
    """
    从渲染图按 face_rect 裁剪人脸并 resize 到 target_size。
    image: [B, 3, H, W], face_rect: [ymin, ymax, xmin, xmax]（与 talking_dataset_readers 一致）或 None
    返回 [B, 3, 5, target_size, target_size]（5 帧用同一帧重复，满足 SyncNet 输入）
    """
    B, C, H, W = image.shape
    if face_rect is not None and len(face_rect) >= 4:
        # talking_dataset_readers: face_rect = [lms[:,1].min, max, lms[:,0].min, max] = [ymin, ymax, xmin, xmax]
        ymin, ymax, xmin, xmax = face_rect[0], face_rect[1], face_rect[2], face_rect[3]
        xmin = max(0, min(xmin, W - 1))
        xmax = max(xmin + 1, min(xmax, W))
        ymin = max(0, min(ymin, H - 1))
        ymax = max(ymin + 1, min(ymax, H))
        crop = image[:, :, ymin:ymax, xmin:xmax]
    else:
        pad = int(min(H, W) * 0.15)
        ymin, ymax = pad, H - pad
        xmin, xmax = pad, W - pad
        if ymax <= ymin or xmax <= xmin:
            crop = image
        else:
            crop = image[:, :, ymin:ymax, xmin:xmax]
    crop = F.interpolate(crop, size=(target_size, target_size), mode="bilinear", align_corners=False)
    crop = crop.unsqueeze(2).repeat(1, 1, 5, 1, 1)  # [B, 3, 5, 224, 224]
    return crop


def compute_sync_loss(
    rendered_images: torch.Tensor,
    viewpoint_cams: list,
    wav_path: str,
    syncnet: object,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """
    计算同步损失 L_sync = ||S_I(Î) - S_A(A)||_2^2

    rendered_images: [B, 3, H, W]
    viewpoint_cams: Camera 列表，需有 face_rect、uid（或 aud_id）
    wav_path: aud_train.wav 或 aud.wav 路径
    syncnet: SyncNetInstance
    """
    B = rendered_images.shape[0]
    if B == 0:
        return None
    mfcc = _extract_mfcc_from_wav(wav_path)
    if mfcc is None:
        return None
    face_list = []
    mfcc_list = []
    for i, cam in enumerate(viewpoint_cams):
        face_rect = getattr(cam, "face_rect", None) or getattr(cam, "lips_rect", None)
        aud_id = getattr(cam, "aud_id", getattr(cam, "uid", i))
        img = rendered_images[i : i + 1]
        face_crop = _crop_face_from_image(img, face_rect)
        face_list.append(face_crop)
        mfcc_win = _get_mfcc_window(mfcc, aud_id)
        if mfcc_win is None:
            return None
        mfcc_list.append(mfcc_win)
    face_batch = torch.cat(face_list, dim=0).to(device)
    # SyncNet 原始训练使用 0-255 范围（cv2.imread），渲染图为 0-1，需缩放
    if face_batch.max() <= 1.0:
        face_batch = face_batch * 255.0
    mfcc_batch = np.concatenate(mfcc_list, axis=0)
    mfcc_t = torch.from_numpy(mfcc_batch).float().to(device)
    try:
        s_lip = syncnet._SyncNetInstance__S__.forward_lip(face_batch)
        s_aud = syncnet._SyncNetInstance__S__.forward_aud(mfcc_t)
        loss = F.mse_loss(s_lip, s_aud)
        return loss
    except Exception:
        return None


def get_sync_loss_weight(iteration: int, fine_start_iter: int, args) -> float:
    """fine 阶段开始后的 warm-up 权重"""
    if args is None:
        return 0.0
    w = getattr(args, "sync_loss_weight", 0.01)
    warmup = getattr(args, "sync_loss_warmup_iters", 2000)
    fine_iter = max(0, iteration - fine_start_iter)
    if fine_iter < warmup:
        return w * (fine_iter / warmup)
    return w


def is_sync_loss_available() -> bool:
    """SyncNet 是否可用"""
    return load_syncnet() is not None


def get_sync_loss_skip_reason() -> Optional[str]:
    """返回不可用原因"""
    load_syncnet()
    return _SYNCNET_LOAD_ERROR if _SYNCNET_INSTANCE is None else None
