"""Canonical facial zones, spatial attention bias, and regional attention loss."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class CanonicalZones(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('projection', torch.eye(4), persistent=False)
        self.register_buffer('view', torch.eye(4), persistent=False)
        self.register_buffer('zone_map', torch.empty(0, 0, dtype=torch.uint8), persistent=False)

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
        if self.projection.shape != (4, 4) or self.view.shape != (4, 4) or self.zone_map.ndim != 2 or not self.ready or (self.zone_map > 2).any():
            raise ValueError('Invalid SZ region definition')
        self.frame_path = data.get('frame_path', '')

    def definition(self):
        if not self.ready:
            raise RuntimeError('SZ regions are not initialized')
        return dict(version=1, projection=self.projection.detach().cpu(), view=self.view.detach().cpu(), zone_map=self.zone_map.detach().cpu(), frame_path=getattr(self, 'frame_path', ''))

    @torch.no_grad()
    def forward(self, xyz):
        if not self.ready:
            raise RuntimeError('Initialize canonical regions before fine forward')
        if xyz.ndim == 3:
            xyz = xyz[0]
        xyz = xyz[:, :3].detach().float()
        h, w = self.zone_map.shape
        hom = torch.cat((xyz, torch.ones_like(xyz[:, :1])), -1)
        clip, view = hom @ self.projection, hom @ self.view
        ndc = clip[:, :2] / (clip[:, 3:4] + 1e-7)
        pixel = torch.stack((((ndc[:, 0] + 1) * w - 1) * .5, ((ndc[:, 1] + 1) * h - 1) * .5), -1)
        valid = torch.isfinite(pixel).all(-1) & (clip[:, 3] > 1e-6) & (view[:, 2] > .2) & (pixel[:, 0] >= 0) & (pixel[:, 0] <= w-1) & (pixel[:, 1] >= 0) & (pixel[:, 1] <= h-1)
        ids = torch.full((xyz.shape[0],), 2, dtype=torch.long, device=xyz.device)
        xy = pixel[valid].round().long()
        ids[valid] = self.zone_map[xy[:, 1], xy[:, 0]].long()
        return ids


def build_zone_definition(camera, landmarks_xy, frame_path=''):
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
        cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(points).astype(np.int32)), 1)
        r = max(1, int(round(radius * face_width)))
        return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1)))
    mouth = roi(lms[48:60], .02).astype(bool) & head
    cheeks = np.stack(((lms[2]+lms[36])/2, (lms[14]+lms[45])/2))
    upper = roi(np.concatenate((lms[17:48], cheeks), 0), .04).astype(bool) & head
    gap = max(1, int(round(.01*face_width)))
    mouth_gap = cv2.dilate(mouth.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*gap+1, 2*gap+1))).astype(bool)
    upper &= ~mouth_gap
    zones = np.full((h, w), 2, np.uint8); zones[upper] = 1; zones[mouth] = 0
    if not mouth.any() or not upper.any():
        raise ValueError('Empty canonical mouth/upper ROI')
    return dict(version=1, projection=camera.full_proj_transform.detach().cpu().float(), view=camera.world_view_transform.detach().cpu().float(), zone_map=torch.from_numpy(zones), frame_path=str(frame_path))


class RegionAttentionBias(nn.Module):
    def __init__(self, n_head, init_strength=0.):
        super().__init__()
        table = torch.zeros(n_head, 3, 2)
        table[:, 0, 0] = init_strength; table[:, 1, 1] = init_strength
        self.table = nn.Parameter(table)

    def forward(self, region_ids, n_tokens):
        if n_tokens != 9:
            raise ValueError('SZ-PAB currently requires the 9-token batch path')
        token_map = self.table.new_zeros(2, 9); token_map[0, 0] = 1; token_map[1, 2:7] = 1
        return (self.table[:, region_ids, :] @ token_map).unsqueeze(0)


def region_stats(attention, region_ids):
    if attention.ndim != 4 or attention.shape[-1] != 9 or region_ids.numel() != attention.shape[-2]:
        raise ValueError('Expected attention[B,L,N,9] matching current Gaussian count')
    att = attention[:, -1]
    audio, au = att[..., 0], att[..., 2:7].sum(-1)
    out = {'zero': att.sum()*0., 'region_ids': region_ids}
    for name, region in (('upper', 1), ('mouth', 0)):
        mask = region_ids == region; count = int(mask.sum().detach().cpu())
        out[name+'_count'] = count
        out[name+'_audio'] = audio[:, mask].mean(-1) if count else None
        out[name+'_au'] = au[:, mask].mean(-1) if count else None
    return out


def raar_loss(stats, margin=.05):
    loss = stats['zero']
    if stats['upper_count']:
        loss = loss + F.relu(margin + stats['upper_audio'] - stats['upper_au']).mean()
    if stats['mouth_count']:
        loss = loss + F.relu(margin + stats['mouth_au'] - stats['mouth_audio']).mean()
    return loss
