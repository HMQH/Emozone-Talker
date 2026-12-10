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

import os
import random
import json
from pathlib import Path
import numpy as np
import torch
from utils.system_utils import searchForMaxIteration
# from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.talking_dataset_readers import sceneLoadTypeCallbacks2
from scene.gaussian_model import GaussianModel
from scene.dataset import FourDGSdataset
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from torch.utils.data import Dataset
from scene.dataset_readers import add_points
from utils.sz_pab import build_zone_definition

from torchvision.utils import save_image
class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, 
                 shuffle=True, resolution_scales=[1.0], load_coarse=False, custom_aud=None, custom_au=None, full_args=None):
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        self.video_cameras = {}

        # 传递 full_args 而不是 args，以便 readTalkingPortraitDatasetInfo 可以访问所有参数
        scene_info = sceneLoadTypeCallbacks2["ER-NeRF"](args.source_path, False, args.eval, custom_aud=custom_aud, custom_au=custom_au, args=full_args if full_args is not None else args)
 
        dataset_type = "ER-NeRF"
        
        self.maxtime = scene_info.maxtime
        self.dataset_type = dataset_type
        self.cameras_extent = scene_info.nerf_normalization["radius"]

        print("Loading Training Cameras")
        self.train_camera = FourDGSdataset(scene_info.train_cameras, args, dataset_type)
        print("Loading Test Cameras")
        self.test_camera = FourDGSdataset(scene_info.test_cameras, args, dataset_type)
        print("Loading Video Cameras")
        self.video_camera = FourDGSdataset(scene_info.video_cameras, args, dataset_type)
        if custom_aud:
            print("Loading Custom Cameras")
            self.custom_camera = FourDGSdataset(scene_info.custom_cameras, args, dataset_type)

        # self.video_camera = cameraList_from_camInfos(scene_info.video_cameras,-1,args)
        xyz_max = scene_info.point_cloud.points.max(axis=0)
        xyz_min = scene_info.point_cloud.points.min(axis=0)
        if args.add_points:
            print("add points.")
            scene_info = scene_info._replace(point_cloud=add_points(scene_info.point_cloud, xyz_max=xyz_max, xyz_min=xyz_min))
        self.gaussians._deformation.deformation_net.set_aabb(xyz_max,xyz_min)
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
            self.gaussians.load_model(os.path.join(self.model_path,
                                                    "point_cloud",
                                                    "iteration_" + str(self.loaded_iter),
                                                   ))
        else:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, self.maxtime)

        # Keep one fixed, checkpointed canonical ROI for all fine-stage forwards.
        dn = self.gaussians._deformation.deformation_net
        sz_enabled = (getattr(dn.args, 'use_sz_pab', False)
                      or getattr(dn.args, 'use_attention_constraint', False))
        if sz_enabled and getattr(dn.args, 'sz_region_mode', 'legacy') == 'canonical':
            region_path = None
            if self.loaded_iter:
                region_path = (Path(self.model_path) / 'point_cloud' /
                               ('iteration_' + str(self.loaded_iter)) / 'sz_regions.pt')
            if region_path is not None and region_path.is_file():
                definition = torch.load(str(region_path), map_location='cpu')
                dn.sz_regions.load_definition(definition)
            else:
                if getattr(dn, 'sz_checkpoint_has_bias', False):
                    raise RuntimeError('SZ-PAB checkpoint is missing sz_regions.pt')
                if len(self.train_camera) == 0:
                    raise RuntimeError('Cannot initialize SZ regions: no training cameras')
                info = self.train_camera.dataset[0]
                camera = self.train_camera[0]
                lms_path = Path(info.full_image_path).with_suffix('.lms')
                if not lms_path.is_file():
                    raise FileNotFoundError('Canonical landmark file not found: ' + str(lms_path))
                # This reader stores landmarks as (y, x); convert to pixel (x, y).
                landmarks_xy = np.loadtxt(str(lms_path))[:, [1, 0]]
                definition = build_zone_definition(camera, landmarks_xy,
                                                   frame_path=info.full_image_path)
                dn.sz_regions.load_definition(definition)

    def save(self, iteration, stage, image=None, image_idx = None):
        if stage == "coarse":
            point_cloud_path = os.path.join(self.model_path, "point_cloud/coarse_iteration_{}".format(iteration))

        else:
            point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        self.gaussians.save_deformation(point_cloud_path)
        dn = self.gaussians._deformation.deformation_net
        if dn.sz_regions.ready:
            torch.save(dn.sz_regions.definition(), os.path.join(point_cloud_path, 'sz_regions.pt'))
        temporal_mode = getattr(dn.args, 'au_temporal_mode', 'legacy')
        if temporal_mode != 'legacy':
            config = {
                'architecture': 'main_scalar',
                'mode': temporal_mode,
                'window': int(getattr(dn.args, 'au_window_size', 8)),
                'channels': ['AU1', 'AU2', 'AU4', 'AU6', 'AU9'],
                'center_index': int(getattr(dn.args, 'au_window_size', 8)) // 2,
                'padding': 'replicate',
                'hidden': int(getattr(dn.args, 'au_temporal_hidden', 128)),
                'shared_dim': int(getattr(dn.args, 'au_shared_dim', 64)),
                'token_layout': 'audio=0,blink=1,AU=2:7,camera=7,null=8',
                'unit': '[0,1]',
            }
            with open(os.path.join(point_cloud_path, 'au_temporal_config.json'), 'w', encoding='utf-8') as handle:
                json.dump(config, handle, indent=2)
        
        if image is not None:
            save_image(image, os.path.join(point_cloud_path, str(image_idx) + ".png"))
        
    def getTrainCameras(self, scale=1.0):
        return self.train_camera
    def getTestCameras(self, scale=1.0):
        return self.test_camera
    def getCustomCameras(self, scale=1.0):
        return self.custom_camera
    def getVideoCameras(self, scale=1.0):
        return self.video_camera