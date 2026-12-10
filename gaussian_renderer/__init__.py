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
import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from time import time 

##0121新增
import os
import sys    
# 将自定义 rasterizer 子模块加入 Python 路径，避免找不到 diff_gaussian_rasterization
_proj_root = os.path.dirname(os.path.dirname(__file__))
_rasterizer_path = os.path.join(_proj_root, "submodules", "custom-bg-depth-diff-gaussian-rasterization")
if os.path.exists(_rasterizer_path) and _rasterizer_path not in sys.path:
    sys.path.insert(0, _rasterizer_path)    
##0121新增结束    
def render_from_batch(viewpoint_cameras, pc : GaussianModel, pipe, random_color= False, scaling_modifier = 1.0, stage="fine", batch_size=1, visualize_attention=False, only_infer = False, canonical_tri_plane_factor_list = None, iteration=None):
    if only_infer:
        time1 = time()
        batch_size = len(viewpoint_cameras)
    means3D = pc.get_xyz.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 3]
    opacity = pc._opacity.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 1]
    shs = pc.get_features.unsqueeze(0).repeat(batch_size, 1, 1, 1) # [B, N, 16, 3]
    scales = pc._scaling.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 3]
    rotations = pc._rotation.unsqueeze(0).repeat(batch_size, 1, 1) # [B, N, 4] 
    attention = None
    colors_precomp = None
    cov3D_precomp = None
     
    aud_features = []
    eye_features = []
    au_au1_features = []
    au_au2_features = []
    au_au4_features = []
    au_eye_features = []
    au_nose_features = []
    rasterizers = []
    gt_imgs = []
    viewspace_point_tensor_list = []
    means2Ds = []
    lips_list = []
    bg_w_torso_list = []
    gt_masks = []
    gt_w_bg = []
    cam_features = []
    
    for viewpoint_camera in viewpoint_cameras:
        screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass
        means2Ds.append(screenspace_points)
        viewspace_point_tensor_list.append(screenspace_points)
        
        if random_color:
            background = torch.rand((3,), dtype=torch.float32, device="cuda")
            bg_image = background[:, None, None] * torch.ones((1, viewpoint_camera.image_height, viewpoint_camera.image_width), device=background.device)
        elif only_infer:
            bg_image = viewpoint_camera.bg_w_torso.to('cuda')
        else: 
            white_or_black = torch.randint(2, (1,)).item()
            background = torch.full((3,), white_or_black, dtype=torch.float32, device="cuda")
            bg_image = background[:, None, None] * torch.ones((1, viewpoint_camera.image_height, viewpoint_camera.image_width), device=background.device)
        
        aud_features.append(viewpoint_camera.aud_f.unsqueeze(0).to(means3D.device))
        eye_features.append(torch.from_numpy(np.array([viewpoint_camera.eye_f])).unsqueeze(0).to(means3D.device))
        cam_features.append(torch.from_numpy(np.concatenate((viewpoint_camera.R.reshape(-1), viewpoint_camera.T.reshape(-1))).reshape(1,-1)).to(means3D.device))
        bg_w_torso_list.append(viewpoint_camera.bg_w_torso.cpu())

        temporal_mode = getattr(pc._deformation.deformation_net.args,
                                'au_temporal_mode', 'legacy')
        if temporal_mode == 'legacy':
            # Keep the original center-frame path for compatibility.
            au_values = (getattr(viewpoint_camera, 'au_au1_f', None),
                         getattr(viewpoint_camera, 'au_au2_f', None),
                         getattr(viewpoint_camera, 'au_au4_f', None),
                         getattr(viewpoint_camera, 'au_eye_f', None),
                         getattr(viewpoint_camera, 'au_nose_f', None))
            targets = (au_au1_features, au_au2_features, au_au4_features,
                       au_eye_features, au_nose_features)
            for value, destination in zip(au_values, targets):
                if value is None:
                    destination.append(torch.zeros((1, 1), device=means3D.device))
                else:
                    destination.append(torch.as_tensor(np.asarray(value), dtype=means3D.dtype,
                                                       device=means3D.device).reshape(1, -1))
        else:
            window_size = getattr(pc._deformation.deformation_net.args,
                                  'au_window_size', 8)
            window = getattr(viewpoint_camera, 'au_window', None)
            if window is None or np.asarray(window).shape != (window_size, 5):
                raise ValueError('CIT-AE requires an aligned AU window[T,5]')
            values = torch.as_tensor(window, dtype=means3D.dtype,
                                     device=means3D.device).unsqueeze(0)
            for j, destination in enumerate((au_au1_features, au_au2_features,
                                               au_au4_features, au_eye_features,
                                               au_nose_features)):
                destination.append(values[:, :, j:j + 1])
        
        bg_image = viewpoint_camera.bg_w_torso.to('cuda')
        
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
            
        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx= tanfovx,
            tanfovy= tanfovy,
            bg=bg_image,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform.cuda(),
            projmatrix=viewpoint_camera.full_proj_transform.cuda(),
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center.cuda(),
            prefiltered=False,
            debug=pipe.debug
        )
        rasterizers.append(GaussianRasterizer(raster_settings=raster_settings))

        bg_mask = viewpoint_camera.head_mask 
        bg_mask = torch.from_numpy(bg_mask).to("cuda")
        gt_image = viewpoint_camera.original_image.cuda()
        gt_w_bg.append(gt_image.unsqueeze(0))
        gt_image = gt_image * bg_mask + bg_image * (~ bg_mask)
        gt_imgs.append(gt_image.unsqueeze(0).cuda())
        lips_list.append(viewpoint_camera.lips_rect)
        bg_mask = bg_mask.to(torch.float).unsqueeze(0).unsqueeze(0)
        gt_masks.append(bg_mask)
    
    if stage == "coarse":
        aud_features, eye_features, cam_features = None, None, None 
        au_au1_features, au_au2_features, au_au4_features, au_eye_features, au_nose_features = None, None, None, None, None
        means3D_final, scales_temp, rotations_temp, opacity_temp, shs_temp = pc._deformation(means3D, scales, rotations, opacity, shs, aud_features, eye_features, cam_features, au_au1_features, au_au2_features, au_au4_features, au_eye_features, au_nose_features)
        if "scales" in canonical_tri_plane_factor_list:
            scales_temp = scales_temp-2
            scales_final = scales_temp
        else: 
            scales_final = scales
            scales_temp = None
        if "rotations" in canonical_tri_plane_factor_list:
            rotations_final = rotations_temp
        else: 
            rotations_final = rotations
            rotations_temp = None
        if "opacity" in canonical_tri_plane_factor_list:
            opacity_final = opacity_temp
        else:
            opacity_final = opacity
            opacity_temp = None
        if "shs" in canonical_tri_plane_factor_list:
            shs_final = shs_temp
        else:
            shs_final = shs
            shs_temp = None
            
        pc.replace_gaussian(scales_temp, rotations_temp, opacity_temp, shs_temp)

        scales_final = pc.scaling_activation(scales_final)
        rotations_final = torch.nn.functional.normalize(rotations_final,dim=2) 
        opacity_final = pc.opacity_activation(opacity_final)

    elif stage == "fine":
        aud_features = torch.cat(aud_features,dim=0)
        eye_features = torch.cat(eye_features,dim=0)
        cam_features = torch.cat(cam_features,dim=0)
        au_au1_features = torch.cat(au_au1_features, dim=0)
        au_au2_features = torch.cat(au_au2_features, dim=0)
        au_au4_features = torch.cat(au_au4_features, dim=0)
        au_eye_features = torch.cat(au_eye_features, dim=0)
        au_nose_features = torch.cat(au_nose_features, dim=0)
        means3D_final, scales_final, rotations_final, opacity_final, shs_final, attention = pc._deformation(
            means3D, scales, rotations, opacity, shs,
            aud_features, eye_features, cam_features,
            au_au1_features, au_au2_features, au_au4_features, au_eye_features, au_nose_features)
                                                                                                    
        scales_final = pc.scaling_activation(scales_final)
        rotations_final = torch.nn.functional.normalize(rotations_final,dim=2) 
        opacity_final = pc.opacity_activation(opacity_final)
        
    
    rendered_image_list = []
    radii_list = []
    depth_list = []
    visibility_filter_list = []
    audio_image_list = []
    eye_image_list = []
    cam_image_list = []
    null_image_list = []
    rendered_lips = []
    gt_lips = []
    
    for idx, rasterizer in enumerate(rasterizers):
        colors_precomp = None
        rendered_image, radii, depth = rasterizer(
            means3D = means3D_final[idx],
            means2D = means2Ds[idx],
            shs = shs_final[idx],
            colors_precomp = colors_precomp,
            opacities = opacity_final[idx],
            scales = scales_final[idx],
            rotations = rotations_final[idx],
            cov3D_precomp = cov3D_precomp,)

        rendered_image_list.append(rendered_image.unsqueeze(0))
        radii_list.append(radii.unsqueeze(0))
        depth_list.append(depth.unsqueeze(0))
        visibility_filter_list.append((radii > 0).unsqueeze(0))
        
        if not only_infer:
            y1,y2,x1,x2 = lips_list[idx]
            lip_crop = rendered_image[:,y1:y2,x1:x2]
            gt_lip_crop = gt_imgs[idx][:,:,y1:y2,x1:x2]
            rendered_lips.append(lip_crop.flatten())
            gt_lips.append(gt_lip_crop.flatten())
            
        audio_image, eye_image ,cam_image, null_image = None, None, None, None
        if visualize_attention:
            colors_precomp = attention.mean(dim=1)[idx,:,0].unsqueeze(1).repeat(1, 3)
            min_val = colors_precomp.min()
            max_val = colors_precomp.max()
            colors_precomp = (colors_precomp - min_val) / (max_val - min_val)

            audio_image, radii, depth = rasterizer(
                means3D = means3D_final[idx],
                means2D = means2Ds[idx],
                shs = None,
                colors_precomp = colors_precomp,
                opacities = opacity_final[idx], 
                scales = scales_final[idx],
                rotations = rotations_final[idx],
                cov3D_precomp = cov3D_precomp,)
                    
            colors_precomp = attention.mean(dim=1)[idx,:,1].unsqueeze(1).repeat(1, 3)
            min_val = colors_precomp.min()
            max_val = colors_precomp.max()
            colors_precomp = (colors_precomp - min_val) / (max_val - min_val)
            
            eye_image, radii, depth = rasterizer(
                means3D = means3D_final[idx],
                means2D = means2Ds[idx],
                shs = None,
                colors_precomp = colors_precomp,
                opacities = opacity_final[idx], 
                scales = scales_final[idx],
                rotations = rotations_final[idx],
                cov3D_precomp = cov3D_precomp,)
            
            colors_precomp = attention.mean(dim=1)[idx,:,5].unsqueeze(1).repeat(1, 3)
            min_val = colors_precomp.min()
            max_val = colors_precomp.max()
            colors_precomp = (colors_precomp - min_val) / (max_val - min_val)
            
            cam_image, radii, depth = rasterizer(
                means3D = means3D_final[idx],
                means2D = means2Ds[idx],
                shs = None,
                colors_precomp = colors_precomp,
                opacities = opacity_final[idx], 
                scales = scales_final[idx],
                rotations = rotations_final[idx],
                cov3D_precomp = cov3D_precomp,)
            
            colors_precomp = attention.mean(dim=1)[idx,:,6].unsqueeze(1).repeat(1, 3)
            min_val = colors_precomp.min()
            max_val = colors_precomp.max()
            colors_precomp = (colors_precomp - min_val) / (max_val - min_val)
            
            null_image, radii, depth = rasterizer(
                means3D = means3D_final[idx],
                means2D = means2Ds[idx],
                shs = None,
                colors_precomp = colors_precomp,
                opacities = opacity_final[idx], 
                scales = scales_final[idx],
                rotations = rotations_final[idx],
                cov3D_precomp = cov3D_precomp,)

            audio_image_list.append(audio_image.unsqueeze(dim=0))
            eye_image_list.append(eye_image.unsqueeze(dim=0))
            cam_image_list.append(cam_image.unsqueeze(dim=0))
            null_image_list.append(null_image.unsqueeze(dim=0))
        
    radii = torch.cat(radii_list,0).max(dim=0).values
    visibility_filter_tensor = torch.cat(visibility_filter_list).any(dim=0)
    rendered_image_tensor = torch.cat(rendered_image_list,0)
    gt_tensor = torch.cat(gt_imgs,0)
    depth_tensor = torch.cat(depth_list,dim=0)
    gt_masks_tensor = torch.cat(gt_masks,dim=0)
    gt_w_bg_tensor = torch.cat(gt_w_bg,dim=0)
    
    audio_image_tensor, eye_image_tensor, null_image_tensor, cam_image_tensor = None, None, None, None
    #1.26新添加修改
    mask_upper_image_tensor, mask_mouth_image_tensor = None, None
    if visualize_attention:
        audio_image_tensor = torch.cat(audio_image_list,0)
        eye_image_tensor = torch.cat(eye_image_list,0)
        cam_image_tensor = torch.cat(cam_image_list, 0)
        null_image_tensor = torch.cat(null_image_list,0)

        # 1.26 新添加：可视化 Mask 范围
        from utils.mask_utils import generate_3d_point_masks_from_coords
        # 用 canonical 点坐标生成 Mask（更稳定，且与训练时 deformation 使用的"原始坐标分区"一致）
        # pc.get_xyz: (N, 3)
        upper_mask, mouth_mask = generate_3d_point_masks_from_coords(pc.get_xyz, method='quantile')
        
        mask_upper_list = []
        mask_mouth_list = []
        for idx in range(len(viewpoint_cameras)):
            # 将 Mask 转换成颜色：符合 Mask 的点设为白色(1,1,1)，其他设为黑色(0,0,0)
            colors_upper = upper_mask.float().unsqueeze(1).repeat(1, 3) # (N, 3)
            colors_mouth = mouth_mask.float().unsqueeze(1).repeat(1, 3) # (N, 3)
            
            img_upper, _, _ = rasterizers[idx](
                means3D = means3D_final[idx],
                means2D = means2Ds[idx],
                shs = None,
                colors_precomp = colors_upper,
                opacities = opacity_final[idx],
                scales = scales_final[idx],
                rotations = rotations_final[idx],
                cov3D_precomp = cov3D_precomp)
            
            img_mouth, _, _ = rasterizers[idx](
                means3D = means3D_final[idx],
                means2D = means2Ds[idx],
                shs = None,
                colors_precomp = colors_mouth,
                opacities = opacity_final[idx],
                scales = scales_final[idx],
                rotations = rotations_final[idx],
                cov3D_precomp = cov3D_precomp)
                
            mask_upper_list.append(img_upper.unsqueeze(0))
            mask_mouth_list.append(img_mouth.unsqueeze(0))
            
        mask_upper_image_tensor = torch.cat(mask_upper_list, 0)
        mask_mouth_image_tensor = torch.cat(mask_mouth_list, 0)
        #1.26新添加结束
    rendered_lips_tensor ,gt_lips_tensor, rendered_w_bg_tensor = None, None, None
    inference_time = None
    
    if not only_infer:
        rendered_lips_tensor = torch.cat(rendered_lips,0)
        gt_lips_tensor = torch.cat(gt_lips,0)
    if only_infer:
        inference_time = time()-time1
        
        
    sz_context = pc._deformation.deformation_net.sz_context if stage == 'fine' else None
    return {"rendered_image_tensor": rendered_image_tensor,
        "gt_tensor":gt_tensor,
        "viewspace_points": screenspace_points,
        "visibility_filter_tensor" : visibility_filter_tensor,
        "viewspace_point_tensor_list" : viewspace_point_tensor_list,
        "radii": radii,
        "depth_tensor": depth_tensor,
        "audio_attention": audio_image_tensor,
        "eye_attention": eye_image_tensor,
        "cam_attention" : cam_image_tensor,
        "null_attention": null_image_tensor,
        "sz": sz_context,
        #1.26新添加修改
        "mask_upper_attention": mask_upper_image_tensor,
        "mask_mouth_attention": mask_mouth_image_tensor,
        #1.26新添加修改结束
        "rendered_lips_tensor":rendered_lips_tensor,
        "gt_lips_tensor":gt_lips_tensor,
        "rendered_w_bg_tensor":rendered_w_bg_tensor,
        "inference_time":inference_time,
        "gt_masks_tensor":gt_masks_tensor,
        "gt_w_bg_tensor":gt_w_bg_tensor,
        #1.26新添加修改
        "attention": attention,
        }
