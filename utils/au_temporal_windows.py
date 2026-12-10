"""Build frame-aligned, clip-aware AU windows for CIT-AE."""
import json
from pathlib import Path

import numpy as np


AU_KEYS = ('au1', 'au2', 'au4', 'eye', 'nose')


def resolve_clip_ranges(length, manifest='', allow_single_clip=False):
    if not manifest:
        if not allow_single_clip:
            raise ValueError('CIT-AE requires a verified clip manifest or explicit single-clip mode')
        return [(0, int(length))]
    data = json.loads(Path(manifest).read_text(encoding='utf-8'))
    if int(data['total_frames']) != int(length):
        raise ValueError('Clip manifest and AU bank length mismatch')
    ranges = [(int(c['start_frame']), int(c['end_frame']) + 1) for c in data['clips']]
    cursor = 0
    for start, end in ranges:
        if start != cursor or not 0 <= start < end <= length:
            raise ValueError('Clip ranges must cover the AU bank without gaps or overlaps')
        cursor = end
    if cursor != length:
        raise ValueError('Clip ranges must cover the complete AU bank')
    return ranges


def pack_au_bank(features):
    columns = [np.asarray(features[k], dtype=np.float32).reshape(-1) for k in AU_KEYS]
    if len({len(c) for c in columns}) != 1:
        raise ValueError('AU channel lengths differ')
    bank = np.stack(columns, axis=-1)
    if bank.shape[0] == 0 or not np.isfinite(bank).all():
        raise ValueError('AU bank is empty or contains NaN/Inf')
    if bank.min() < -1e-5 or bank.max() > 1.00001:
        raise ValueError('AU bank must be normalized to [0,1]')
    return bank


def build_split_windows(bank, frame_ids, clip_ranges, window=8):
    bank = np.asarray(bank, dtype=np.float32)
    if bank.ndim != 2 or bank.shape[1] != 5 or not np.isfinite(bank).all():
        raise ValueError('Expected finite AU bank[N,5]')
    if window < 2 or window % 2:
        raise ValueError('window must be even and >=2')
    ids = np.asarray(frame_ids, dtype=np.int64)
    if ids.ndim != 1 or not len(ids) or len(np.unique(ids)) != len(ids):
        raise ValueError('Split frame IDs must be nonempty and unique')
    if ids.min() < 0 or ids.max() >= len(bank):
        raise ValueError('Split frame ID is outside AU bank')
    clip = np.full(len(bank), -1, dtype=np.int64)
    for i, (start, end) in enumerate(clip_ranges):
        if not 0 <= start < end <= len(bank) or (clip[start:end] != -1).any():
            raise ValueError('Invalid or overlapping clip ranges')
        clip[start:end] = i
    if (clip == -1).any():
        raise ValueError('Clip ranges must cover bank without holes')
    ordered = np.sort(ids)
    runs, first = [], 0
    for j in range(1, len(ordered)):
        if ordered[j] != ordered[j - 1] + 1 or clip[ordered[j]] != clip[ordered[j - 1]]:
            runs.append(ordered[first:j])
            first = j
    runs.append(ordered[first:])
    offsets = np.arange(-window // 2, window // 2, dtype=np.int64)
    windows, provenance = {}, {}
    padded = 0
    for run in runs:
        low, high = int(run[0]), int(run[-1])
        for frame_id in run:
            wanted = int(frame_id) + offsets
            used = np.clip(wanted, low, high)
            padded += int((used != wanted).sum())
            windows[int(frame_id)] = bank[used].copy()
            provenance[int(frame_id)] = used.copy()
    summary = dict(frames=len(ids), runs=len(runs),
                   pad_fraction=float(padded / (len(ids) * window)),
                   singleton_runs=sum(len(run) == 1 for run in runs))
    return windows, provenance, summary
