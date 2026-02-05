
import cv2
import numpy as np
import os
import time
import re
import gc
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, colorchooser
from PIL import Image, ImageTk
from collections import deque

# Avoid OpenMP duplicate runtime crash when importing torch on Windows
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


try:
    import torch
    import torch.nn.functional as F
    torch.backends.cudnn.benchmark = True
except Exception as e:
    torch = None
    F = None
    print(f"[!] 导入 torch 失败: {e}")

# ================= 配置区 (保持与原版一致) =================
# ROOT_DIR = 'E:\\data\\12-29'
ROOT_DIR = 'E:\\data\\2025-11-28'
EXTERNAL_CONFIG_DIR = 'E:\\data\\12-29_avi\\npy' 

# 默认参数
FPS = 20
FRAME_SKIP = 1
SUBFOLDER_INDEX = 0  
LOWRES_TINT_COLOR = (0, 0, 255)  
LOWRES_TINT_ALPHA = 0.20          
DOWNSAMPLE_RATIO = 8                 
LOWRES_CAMERAS_DEMO = [(r, c) for r in range(5) for c in range(5)] 
VIG_K1 = 1.51
VIG_K2 = 1.22
WEIGHT_EPSILON = 10.0  
FOCAL_LENGTH_MM = 10.0
PIXEL_SIZE_UM = 3.45
RAW_WIDTH = 1440
RAW_HEIGHT = 1080
DTYPE = np.uint8
F_PIX = (FOCAL_LENGTH_MM * 1000) / PIXEL_SIZE_UM 
GRID_ROWS = 5
GRID_COLS = 5
CENTER_IDX = (GRID_ROWS // 2) * GRID_COLS + (GRID_COLS // 2) + 1
CAM_OFFSETS = [0] * 25 

ENABLE_SPHERICAL_PROJECTION = True
ENABLE_VIGNETTING_CORR = True
ENABLE_EXPOSURE_COMPENSATION = True
ENABLE_EXTERNAL_QUALITY_CONFIG = False

# ================= 辅助函数 =================

def get_lowres_flag(r, c, frame_num, non_uniform_enabled):
    if not non_uniform_enabled: return False
    return (r, c) in LOWRES_CAMERAS_DEMO

def get_target_folder(cam_folder, index):
    if not os.path.exists(cam_folder): return None
    if index == 0: return cam_folder
    subs = sorted([d for d in os.listdir(cam_folder) if os.path.isdir(os.path.join(cam_folder, d))])
    actual_idx = index - 1
    if 0 <= actual_idx < len(subs): return os.path.join(cam_folder, subs[actual_idx])
    return None

def extract_frame_number(filename):
    nums = re.findall(r'\d+', filename)
    return int(nums[-1]) if nums else 0

def apply_background(bgr_img, mask, mode, return_alpha=False):
    if mask is None:
        return bgr_img, None
    if mode == "white":
        out = bgr_img.copy()
        out[~mask] = 255
        return out, None
    if mode == "transparent":
        display = bgr_img.copy()
        display[~mask] = 255
        bgra = None
        if return_alpha:
            bgra = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2BGRA)
            alpha = (mask.astype(np.uint8) * 255)
            bgra[:, :, 3] = alpha
        return display, bgra
    return bgr_img, None

# AVI Cache
_avi_caps = {}
_avi_locks = {}
_avi_cache_lock = threading.Lock()

def load_image_file(path, width, height, dtype):
    if not path: return None

    # Check for AVI special format
    if "AVI_FRAME:" in path:
        try:
            dirname, basename = os.path.split(path)
            parts = basename.split(':')
            if len(parts) >= 3 and parts[0] == "AVI_FRAME":
                avi_name = parts[1]
                frame_idx = int(parts[2])
                real_avi_path = os.path.join(dirname, avi_name)
                
                with _avi_cache_lock:
                    if real_avi_path not in _avi_locks:
                        _avi_locks[real_avi_path] = threading.Lock()
                    file_lock = _avi_locks[real_avi_path]
                
                with file_lock:
                    if real_avi_path not in _avi_caps:
                        cap = cv2.VideoCapture(real_avi_path)
                        if not cap.isOpened():
                            # print(f"[!] Failed to open AVI: {real_avi_path}")
                            return None
                        _avi_caps[real_avi_path] = cap
                    else:
                        cap = _avi_caps[real_avi_path]
                    
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    if ret: return frame
                    return None
        except Exception as e:
            print(f"[!] AVI Read Error: {e}")
            return None

    if not os.path.exists(path): return None
    try:
        lower_path = path.lower()
        if lower_path.endswith('.bmp'):
            return cv2.imread(path)
        elif lower_path.endswith('.raw'):
            raw_data = np.fromfile(path, dtype=dtype)
            img = raw_data.reshape((height, width))
            return cv2.cvtColor(img, cv2.COLOR_BayerBG2BGR)
        return None
    except Exception: return None

def generate_vignetting_gain_map(width, height, k1, k2):
    cx, cy = width / 2.0, height / 2.0                                                                                        
    x = np.arange(width, dtype=np.float32) 
    y = np.arange(height, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    dist_sq = (xv - cx)**2 + (yv - cy)**2
    max_dist_sq = cx**2 + cy**2
    r_sq = dist_sq / max_dist_sq
    gain_map = 1.0 + (k1 * r_sq) + (k2 * np.power(r_sq, 3.0))
    gain_map_corrected = np.power(gain_map, 1.0 / 2.2)
    return np.dstack([gain_map_corrected] * 3).astype(np.float32)

def calculate_single_homography(img_template, img_source):
    scale = 1
    h, w = img_template.shape[:2]
    small_size = (w // scale, h // scale)
    tmpl_small = cv2.resize(img_template, small_size, interpolation=cv2.INTER_LINEAR)
    src_small = cv2.resize(img_source, small_size, interpolation=cv2.INTER_LINEAR)
    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.03, edgeThreshold=15)
    kp_tmpl, des_tmpl = sift.detectAndCompute(tmpl_small, None)
    kp_src, des_src = sift.detectAndCompute(src_small, None)
    if des_tmpl is None or des_src is None or len(kp_tmpl) < 10 or len(kp_src) < 10:
        return None
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(des_tmpl, des_src, k=2) 
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance: 
            good_matches.append(m)
    if len(good_matches) < 8: 
        return None
    src_pts = np.float32([kp_src[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_tmpl[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H_small = None
    mask = None
    try:
        H_small, mask = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 1.0, maxIters=3000)
    except AttributeError:
        H_small, mask = cv2.findHomography(src_pts, dst_pts, cv2.LMEDS)
    if H_small is None: return None
    final_inliers_count = 0
    if mask is not None:
        inliers_mask = mask.ravel() == 1
        final_inliers_count = np.sum(inliers_mask)
        threshold = 25
        if final_inliers_count > threshold:
            src_inliers = src_pts[inliers_mask]
            dst_inliers = dst_pts[inliers_mask]
            H_refined, _ = cv2.findHomography(src_inliers, dst_inliers, method=0)
            if H_refined is not None: H_small = H_refined
        else: return None
    else: return None
    H = H_small.copy()
    H[0, 2] *= scale; H[1, 2] *= scale; H[2, 0] /= scale; H[2, 1] /= scale
    return H

def calculate_global_transforms(homographies, images, center_idx):
    global_transforms = {center_idx: np.identity(3, dtype=np.float64)}
    queue = deque([center_idx]); visited = {center_idx}
    while queue:
        i = queue.popleft()
        r_i, c_i = divmod(i-1, 5)
        for dr, dc in [(0,1), (0,-1), (1,0), (-1,0)]:
            r_j, c_j = r_i+dr, c_i+dc
            j = r_j*5+c_j+1
            if 1 <= j <= 25 and j not in visited:
                H = homographies.get((j, i))
                if H is not None: H = np.linalg.inv(H)
                else: H = homographies.get((i, j))
                if H is not None:
                    global_transforms[j] = global_transforms[i] @ H
                    visited.add(j); queue.append(j)
    corners = np.float32([[0,0],[RAW_WIDTH,0],[RAW_WIDTH,RAW_HEIGHT],[0,RAW_HEIGHT]]).reshape(-1,1,2)
    all_c = [cv2.perspectiveTransform(corners, G) for G in global_transforms.values()]
    all_c = np.concatenate(all_c, axis=0)
    gx0, gy0 = RAW_WIDTH / 2.0, RAW_HEIGHT / 2.0
    x_min_raw, y_min_raw = all_c.min(axis=0).ravel()
    x_max_raw, y_max_raw = all_c.max(axis=0).ravel()
    dist_x = max(abs(x_max_raw - gx0), abs(x_min_raw - gx0))
    dist_y = max(abs(y_max_raw - gy0), abs(y_min_raw - gy0))
    x_min, x_max = int(gx0 - dist_x), int(gx0 + dist_x)
    y_min, y_max = int(gy0 - dist_y), int(gy0 + dist_y)
    T_shift = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
    final_transforms = {i: T_shift @ G for i, G in global_transforms.items()}
    bboxes = {}
    for i, G in final_transforms.items():
        tc = cv2.perspectiveTransform(corners, G)
        bx, by = np.int32(tc.min(axis=0).ravel()), np.int32(tc.max(axis=0).ravel())
        bboxes[i] = (max(0, bx[0]), max(0, bx[1]), min(x_max-x_min, by[0])-bx[0], min(y_max-y_min, by[1])-bx[1])
    return final_transforms, (int(x_max-x_min), int(y_max-y_min)), bboxes

def generate_map_storage(images, final_transforms, stitched_bboxes, canvas_size, projection_type='spherical'):
    map_storage = {}
    cx, cy = canvas_size[0] / 2.0, canvas_size[1] / 2.0
    for i, bbox in stitched_bboxes.items():
        G_prime = final_transforms[i]; x_min, y_min, w_roi, h_roi = bbox
        G_inv = np.linalg.inv(G_prime)
        mx, my = np.meshgrid(np.arange(x_min, x_min+w_roi), np.arange(y_min, y_min+h_roi))
        mx, my = mx.astype(np.float32), my.astype(np.float32)
        
        if projection_type == 'spherical':
            dx, dy = mx - cx, my - cy
            r_sph = np.maximum(np.sqrt(dx*dx + dy*dy), 1e-5)
            theta = np.clip(r_sph / F_PIX, 0, 1.48)
            scale = np.tan(theta) / theta
            mx, my = cx + dx*scale, cy + dy*scale
        elif projection_type == 'cylindrical':
            dx, dy = mx - cx, my - cy
            theta = dx / F_PIX
            # Clip theta to avoid explosion near pi/2
            theta = np.clip(theta, -1.5, 1.5)
            mx = cx + F_PIX * np.tan(theta)
            my = cy + dy / np.cos(theta)
        
        src_pts = cv2.perspectiveTransform(np.stack((mx, my), axis=2).reshape(-1, 1, 2), G_inv)
        m_x, m_y = src_pts[:, 0, 0].reshape(h_roi, w_roi).astype(np.float32), src_pts[:, 0, 1].reshape(h_roi, w_roi).astype(np.float32)
        
        m1, m2 = cv2.convertMaps(m_x, m_y, cv2.CV_16SC2)
        mask_src = np.full((RAW_HEIGHT, RAW_WIDTH), 255, dtype=np.uint8)
        warped_mask = cv2.remap(mask_src, m1, m2, cv2.INTER_LINEAR)
        weight = warped_mask.astype(np.float32) / 255.0
        weight[weight < 0.05] = 0
        
        map_storage[i] = {'bbox': bbox, 'map_x': m_x, 'map_y': m_y, 'weight': weight}
    return map_storage

def calculate_gain_compensations(images, final_transforms, stitched_bboxes, canvas_size):
    if not ENABLE_EXPOSURE_COMPENSATION: return {i: 1.0 for i in images.keys()}
    gains = {CENTER_IDX: 1.0}; queue = deque([CENTER_IDX]); visited = {CENTER_IDX}
    warped_cache = {}
    vig_map_cpu = None
    if ENABLE_VIGNETTING_CORR:
        vig_map_cpu = generate_vignetting_gain_map(RAW_WIDTH, RAW_HEIGHT, VIG_K1, VIG_K2)

    def apply_vig_cpu(img):
        if vig_map_cpu is None: return img
        return np.clip(img.astype(np.float32) * vig_map_cpu, 0, 255).astype(np.uint8)

    def get_warped_gray(idx):
        if idx in warped_cache: return warped_cache[idx]
        img = images[idx]
        img = apply_vig_cpu(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        x, y, w, h = stitched_bboxes[idx]
        H_adj = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=np.float32) @ final_transforms[idx]
        warped = cv2.warpPerspective(gray, H_adj, (w, h), flags=cv2.INTER_LINEAR)
        warped_cache[idx] = ((x, y, w, h), warped)
        return (x, y, w, h), warped

    while queue:
        curr_idx = queue.popleft()
        curr_gain = gains[curr_idx]
        curr_bbox, curr_img = get_warped_gray(curr_idx)
        r_curr, c_curr = divmod(curr_idx - 1, GRID_COLS)
        for dr, dc in [(0,1), (0,-1), (1,0), (-1,0)]:
            nr, nc = r_curr + dr, c_curr + dc
            n_idx = nr * GRID_COLS + nc + 1
            if 0 <= nr < 5 and 0 <= nc < 5 and n_idx in images and n_idx not in visited:
                target_bbox, target_img = get_warped_gray(n_idx)
                ix, iy = max(curr_bbox[0], target_bbox[0]), max(curr_bbox[1], target_bbox[1])
                iw = min(curr_bbox[0]+curr_bbox[2], target_bbox[0]+target_bbox[2]) - ix
                ih = min(curr_bbox[1]+curr_bbox[3], target_bbox[1]+target_bbox[3]) - iy
                if iw > 10 and ih > 10:
                    roi_curr = curr_img[iy-curr_bbox[1]:iy-curr_bbox[1]+ih, ix-curr_bbox[0]:ix-curr_bbox[0]+iw]
                    roi_next = target_img[iy-target_bbox[1]:iy-target_bbox[1]+ih, ix-target_bbox[0]:ix-target_bbox[0]+iw]
                    mask = (roi_curr > 5) & (roi_curr < 250) & (roi_next > 5) & (roi_next < 250)
                    if np.sum(mask) > 100:
                        ratio = np.mean(roi_curr[mask]) / (np.mean(roi_next[mask]) + 1e-5)
                        gains[n_idx] = curr_gain * np.clip(ratio, 0.5, 2.0)
                        visited.add(n_idx); queue.append(n_idx)
                    else: gains[n_idx] = curr_gain
    return gains

def build_maps_and_get_tasks(grid_paths, avi_video_index=0):
    camera_maps = [[{} for _ in range(5)] for _ in range(5)]
    
    # Check for AVI mode
    use_avi = False
    first_path = None
    for r in range(5):
        for c in range(5):
            if grid_paths[r][c] and os.path.exists(grid_paths[r][c]):
                first_path = grid_paths[r][c]
                break
        if first_path: break
        
    if first_path:
        avis = [f for f in os.listdir(first_path) if f.lower().endswith('.avi')]
        if avis:
            use_avi = True
            print(f"[*] 检测到 AVI 文件，启用 AVI 模式 (Index: {avi_video_index})")

    if use_avi:
        for r in range(5):
            for c in range(5):
                path = grid_paths[r][c]
                if path and os.path.exists(path):
                    avis = sorted([f for f in os.listdir(path) if f.lower().endswith('.avi')])
                    if avi_video_index < len(avis):
                        avi_name = avis[avi_video_index]
                        avi_full_path = os.path.join(path, avi_name)
                        cap = cv2.VideoCapture(avi_full_path)
                        if cap.isOpened():
                            cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            cap.release()
                            for i in range(cnt):
                                # 1-based frame index for consistency
                                camera_maps[r][c][i+1] = f"AVI_FRAME:{avi_name}:{i}"
                        else:
                            print(f"[!] 无法打开 AVI: {avi_full_path}")
                            return [], []
                    else:
                        print(f"[!] {path} 中没有足够的 AVI 文件 (需要 index {avi_video_index})")
                        return [], []
                else: return [], []
        ref_f = sorted(camera_maps[2][2].keys())
    else:
        for r in range(5):
            for c in range(5):
                path = grid_paths[r][c]
                if path and os.path.exists(path):
                    for f in os.listdir(path):
                        if f.lower().endswith(('.raw', '.bmp')): camera_maps[r][c][extract_frame_number(f)] = f
                else: return [], []
        ref_f = sorted(camera_maps[2][2].keys())

    # 这里我们只返回列表，不做复杂的 FRAME_RANGE 过滤，除非用户指定
    # 简单过滤保证所有相机都有图
    valid = [f for f in ref_f if all((f+CAM_OFFSETS[r*5+c]) in camera_maps[r][c] for r in range(5) for c in range(5))]
    return valid, camera_maps

# ================= GPU Stitcher =================

class GpuStitcher:
    def __init__(self, map_storage, canvas_size, vig_map, gain_scalars, transforms, projection_type='spherical'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            print(f"[*] GpuStitcher initialized on CUDA: {torch.cuda.get_device_name(0)}")
        else:
            print(f"[*] GpuStitcher initialized on {self.device}")
        
        self.canvas_size = canvas_size
        self.transforms = transforms
        self.projection_type = projection_type
        
        if vig_map is not None:
            vig = torch.from_numpy(vig_map).permute(2, 0, 1).unsqueeze(0)
            self.vig_map = vig.to(self.device)
        else:
            self.vig_map = None
            
        self.gain_scalars = gain_scalars
        self.cam_resources = {}
        
        for i, item in map_storage.items():
            bbox = item['bbox'] 
            m_x = item['map_x'] 
            m_y = item['map_y'] 
            weight = item['weight'] 
            
            grid_x = 2.0 * (m_x + 0.5) / RAW_WIDTH - 1.0
            grid_y = 2.0 * (m_y + 0.5) / RAW_HEIGHT - 1.0
            
            grid = np.stack((grid_x, grid_y), axis=2).astype(np.float32)
            grid_tensor = torch.from_numpy(grid).unsqueeze(0).to(self.device)
            weight_tensor = torch.from_numpy(weight).unsqueeze(0).unsqueeze(0).to(self.device)
            
            self.cam_resources[i] = {
                'bbox': bbox,
                'grid': grid_tensor,
                'weight': weight_tensor
            }
            
        self.h_canv, self.w_canv = canvas_size[1], canvas_size[0]
        self.lowres_tint_color = torch.tensor(LOWRES_TINT_COLOR, device=self.device).view(1, 3, 1, 1)
        self.lowres_tint_alpha = LOWRES_TINT_ALPHA
        
        self.source_borders_cache = {}
        # Precompute borders logic
        cx_s, cy_s = self.w_canv / 2.0, self.h_canv / 2.0
        pts = np.array([[0, 0], [RAW_WIDTH, 0], [RAW_WIDTH, RAW_HEIGHT], [0, RAW_HEIGHT]], dtype=np.float32).reshape(-1, 1, 2)
        
        for i, H_mat in self.transforms.items():
            trans_pts = cv2.perspectiveTransform(pts, H_mat).reshape(-1, 2)
            if self.projection_type == 'spherical':
                dx = trans_pts[:, 0] - cx_s
                dy = trans_pts[:, 1] - cy_s
                r_planar = np.sqrt(dx*dx + dy*dy)
                r_planar = np.maximum(r_planar, 1e-5)
                theta = np.arctan(r_planar / F_PIX)
                r_sph = F_PIX * theta
                scale_factor = r_sph / r_planar
                trans_pts[:, 0] = cx_s + dx * scale_factor
                trans_pts[:, 1] = cy_s + dy * scale_factor
            elif self.projection_type == 'cylindrical':
                dx = trans_pts[:, 0] - cx_s
                dy = trans_pts[:, 1] - cy_s
                theta = np.arctan(dx / F_PIX)
                x_cyl = cx_s + F_PIX * theta
                y_cyl = cy_s + F_PIX * dy / np.sqrt(dx*dx + F_PIX*F_PIX)
                trans_pts[:, 0] = x_cyl
                trans_pts[:, 1] = y_cyl
            self.source_borders_cache[i] = trans_pts.astype(np.int32).reshape(-1, 1, 2)

    def process_frame(self, ref_frame_num, images_dict,
                      non_uniform_view=False,
                      enable_lowres_tint=False,
                      draw_source_borders=False,
                      manual_mask_map=None,
                      mask_color=(0, 0, 255),
                      mask_alpha=0.0,
                      mask_enabled=False,
                      global_lowres=False,
                      manual_lowres_mask=None,
                      return_individual_warps=False,
                      return_raw_frames=False,
                      background_mode="white",
                      return_alpha=False):
        
        numerator = torch.zeros((1, 3, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        denominator = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        
        lowres_accum = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        highres_accum = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        mask_accum = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        
        individual_warps = {} # To store warped images if requested
        raw_frames = {} # To store raw images if requested

        source_borders_to_draw = []

        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                cam_idx = r * GRID_COLS + c + 1
                if cam_idx not in self.cam_resources: continue
                if cam_idx not in images_dict or images_dict[cam_idx] is None: continue
                
                img_np = images_dict[cam_idx]
                target_frame_num = ref_frame_num + CAM_OFFSETS[r * 5 + c]
                is_low = get_lowres_flag(r, c, target_frame_num, non_uniform_view)

                if global_lowres:
                    is_low = True

                mask_on = False
                if mask_enabled and manual_mask_map is not None:
                    mask_on = manual_mask_map.get((r, c), False)

                manual_override = False
                if manual_lowres_mask is not None and (r, c) in manual_lowres_mask:
                    val = manual_lowres_mask[(r, c)]
                    if val is not None:
                        is_low = val
                        manual_override = True

                if return_raw_frames:
                    raw_frames[cam_idx] = np.ascontiguousarray(img_np)

                img_tensor = torch.from_numpy(img_np).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
                
                if ENABLE_VIGNETTING_CORR and self.vig_map is not None:
                    img_tensor = img_tensor * self.vig_map
                    img_tensor = torch.clamp(img_tensor, 0, 255)
                    
                if self.gain_scalars and cam_idx in self.gain_scalars:
                    img_tensor = img_tensor * self.gain_scalars[cam_idx]
                    img_tensor = torch.clamp(img_tensor, 0, 255)
                    
                if is_low:
                    img_tensor = F.interpolate(img_tensor, scale_factor=1.0/DOWNSAMPLE_RATIO, mode='area')
                    
                res = self.cam_resources[cam_idx]
                grid = res['grid']
                weight = res['weight']
                bbox = res['bbox'] # x, y, w, h
                
                sample_mode = 'nearest' if is_low else 'bilinear'
                warped = F.grid_sample(img_tensor, grid, mode=sample_mode, padding_mode='zeros', align_corners=False)
                
                x, y, w, h = bbox
                fusion_scale = 1.0 # Average fusion (was 0.01 if is_low else 1.0)
                
                roi_num = numerator[:, :, y:y+h, x:x+w]
                roi_den = denominator[:, :, y:y+h, x:x+w]
                
                numerator[:, :, y:y+h, x:x+w] = roi_num + warped * fusion_scale
                denominator[:, :, y:y+h, x:x+w] = roi_den + weight * fusion_scale
                
                if is_low:
                    lowres_accum[:, :, y:y+h, x:x+w] += weight
                else:
                    highres_accum[:, :, y:y+h, x:x+w] += weight

                if mask_on:
                    mask_accum[:, :, y:y+h, x:x+w] += weight
                
                if return_individual_warps:
                    w_np = warped.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
                    w_np = np.ascontiguousarray(w_np)
                    individual_warps[cam_idx] = w_np
                    
                if draw_source_borders and cam_idx in self.source_borders_cache:
                    source_borders_to_draw.append(self.source_borders_cache[cam_idx])

        final_canvas = numerator / torch.clamp(denominator, min=1e-6)
        final_canvas = torch.clamp(final_canvas, 0, 255)
        
        if enable_lowres_tint:
            final_tint_mask = torch.clamp(lowres_accum, 0, 1.0)
            if final_tint_mask.max() > 0.01:
                alpha_map = final_tint_mask.repeat(1, 3, 1, 1) * self.lowres_tint_alpha
                final_canvas = final_canvas * (1.0 - alpha_map) + self.lowres_tint_color * alpha_map
                final_canvas = torch.clamp(final_canvas, 0, 255)

        if mask_enabled and mask_alpha > 0:
            final_mask = torch.clamp(mask_accum, 0, 1.0)
            if final_mask.max() > 0.01:
                alpha_map = final_mask.repeat(1, 3, 1, 1) * mask_alpha
                mask_color_tensor = torch.tensor(mask_color, device=self.device).view(1, 3, 1, 1)
                final_canvas = final_canvas * (1.0 - alpha_map) + mask_color_tensor * alpha_map
                final_canvas = torch.clamp(final_canvas, 0, 255)

        res_np = final_canvas.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
        res_np = np.ascontiguousarray(res_np)

        # Compute stitched-region mask for background handling
        mask = (denominator.squeeze(0).squeeze(0) > 1e-6).detach().cpu().numpy()
        res_bgr, res_bgra = apply_background(res_np, mask, background_mode, return_alpha=return_alpha)
        
        if draw_source_borders and source_borders_to_draw:
            cv2.polylines(res_bgr, source_borders_to_draw, True, (200, 200, 200), 1, cv2.LINE_AA)
        
        if return_individual_warps:
            if return_raw_frames:
                if return_alpha:
                    return res_bgr, res_bgra, individual_warps, raw_frames
                return res_bgr, individual_warps, raw_frames
            if return_alpha:
                return res_bgr, res_bgra, individual_warps
            return res_bgr, individual_warps
        if return_raw_frames:
            if return_alpha:
                return res_bgr, res_bgra, raw_frames
            return res_bgr, raw_frames
        if return_alpha:
            return res_bgr, res_bgra
        return res_bgr

# ================= Engine & GUI =================

class StitcherEngine:
    def __init__(self, root_dir, config_dir):
        self.root_dir = root_dir
        self.config_dir = config_dir
        self.stitcher = None
        self.tasks = []
        self.camera_maps = []
        self.grid_paths = []
        self.is_calibrated = False
        self.canvas_size = (0, 0)
        
        # Cache for re-initialization
        self.calib_images = None
        self.final_transforms = None
        self.stitched_bboxes = None
        self.vig_map = None
        self.gain_scalars = None
        self.current_projection_type = 'spherical' # Default
        
    def calibrate(self, progress_callback=None, avi_video_index=0, ref_frame=None):
        if progress_callback: progress_callback("加载配置...")
        
        self.grid_paths = [[get_target_folder(os.path.join(self.root_dir, f"Camera{r}-{c}"), SUBFOLDER_INDEX) for c in range(1,6)] for r in range(1,6)]
        self.tasks, self.camera_maps = build_maps_and_get_tasks(self.grid_paths, avi_video_index)
        
        if not self.tasks:
            raise Exception("No valid tasks found")
            
        if progress_callback: progress_callback("加载标定图像...")
        self.calib_images = {}
        
        if ref_frame is not None and ref_frame in self.tasks:
            calib_ref = ref_frame
        else:
            calib_ref = self.tasks[len(self.tasks)//2]
            
        for r in range(5):
            for c in range(5):
                idx = r*5+c+1
                name = self.camera_maps[r][c].get(calib_ref + CAM_OFFSETS[idx-1])
                if name: 
                    self.calib_images[idx] = load_image_file(os.path.join(self.grid_paths[r][c], name), RAW_WIDTH, RAW_HEIGHT, DTYPE)
        
        if progress_callback: progress_callback("计算特征匹配...")
        homographies = {}
        for r in range(5):
            for c in range(5):
                idx = r*5+c+1
                if c < 4: 
                    H = calculate_single_homography(self.calib_images[idx], self.calib_images[idx+1])
                    if H is not None: homographies[(idx, idx+1)] = H
                if r < 4: 
                    H = calculate_single_homography(self.calib_images[idx], self.calib_images[idx+5])
                    if H is not None: homographies[(idx, idx+5)] = H
                    
        if progress_callback: progress_callback("计算全局变换...")
        self.final_transforms, self.canvas_size, self.stitched_bboxes = calculate_global_transforms(homographies, self.calib_images, CENTER_IDX)
        
        if progress_callback: progress_callback("生成映射表...")
        # Initial map generation using default spherical mode
        map_storage = generate_map_storage(self.calib_images, self.final_transforms, self.stitched_bboxes, self.canvas_size, projection_type=self.current_projection_type)
        
        self.vig_map = generate_vignetting_gain_map(RAW_WIDTH, RAW_HEIGHT, VIG_K1, VIG_K2) if ENABLE_VIGNETTING_CORR else None
        
        if progress_callback: progress_callback("计算增益补偿...")
        self.gain_scalars = calculate_gain_compensations(self.calib_images, self.final_transforms, self.stitched_bboxes, self.canvas_size)
        
        if progress_callback: progress_callback("初始化 Stitcher...")
        if torch is not None:
            self.stitcher = GpuStitcher(map_storage, self.canvas_size, self.vig_map, self.gain_scalars, self.final_transforms, projection_type=self.current_projection_type)
        else:
            raise Exception("CPU Stitcher not implemented in this tool yet")
            
        self.is_calibrated = True

    def reinitialize_stitcher(self, projection_type):
        if not self.is_calibrated: return
        print(f"[*] Re-initializing stitcher with projection_type={projection_type}...")
        self.current_projection_type = projection_type
        map_storage = generate_map_storage(self.calib_images, self.final_transforms, self.stitched_bboxes, self.canvas_size, projection_type=self.current_projection_type)
        self.stitcher = GpuStitcher(map_storage, self.canvas_size, self.vig_map, self.gain_scalars, self.final_transforms, projection_type=self.current_projection_type)
        
    def render_frame(self, frame_num, non_uniform, lowres_tint, projection_type, manual_mask_map=None, mask_color=(0, 0, 255), mask_alpha=0.0, mask_enabled=False, global_lowres=False, manual_lowres_mask=None, return_individual_warps=False, return_raw_frames=False, background_mode="white", return_alpha=False):
        if not self.stitcher: return None
        
        # Check if projection mode changed
        if projection_type != self.current_projection_type:
            self.reinitialize_stitcher(projection_type)
        
        batch_images = {}
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                idx = r * GRID_COLS + c + 1
                target_frame_num = frame_num + CAM_OFFSETS[r * 5 + c]
                filename = self.camera_maps[r][c].get(target_frame_num)
                path = self.grid_paths[r][c]
                if filename and path:
                    img = load_image_file(os.path.join(path, filename), RAW_WIDTH, RAW_HEIGHT, DTYPE)
                    if img is not None:
                        batch_images[idx] = img
                        
        res = self.stitcher.process_frame(
            frame_num, batch_images, 
            non_uniform_view=non_uniform,
            enable_lowres_tint=lowres_tint,
            draw_source_borders=False,
            manual_mask_map=manual_mask_map,
            mask_color=mask_color,
            mask_alpha=mask_alpha,
            mask_enabled=mask_enabled,
            global_lowres=global_lowres,
            manual_lowres_mask=manual_lowres_mask,
            return_individual_warps=return_individual_warps,
            return_raw_frames=return_raw_frames,
            background_mode=background_mode,
            return_alpha=return_alpha
        )
        return res

class StitcherApp:
    def __init__(self, root):
        self.root = root
        self.root.title("OmniStitch Single Frame Tool")
        self.engine = StitcherEngine(ROOT_DIR, EXTERNAL_CONFIG_DIR)
        
        self.manual_lowres_mask = {} # (r, c) -> True/False/None
        self.manual_mask_map = {}
        self.mask_color = (0, 0, 255)
        self.mask_alpha_var = tk.DoubleVar(value=0.3)
        self.mask_enabled_var = tk.BooleanVar(value=True)
        
        self.create_widgets()
        
        # Start calibration in thread
        threading.Thread(target=self.run_calibration, daemon=True).start()
        
    def create_widgets(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Left Panel
        left_panel = ttk.Frame(main_frame, width=200)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        ttk.Label(left_panel, text="Settings", font=("Arial", 12, "bold")).pack(pady=(0, 10), anchor="w")
        
        # AVI Index
        ttk.Label(left_panel, text="AVI Video Index:").pack(anchor="w")
        self.avi_index_var = tk.IntVar(value=0)
        self.avi_index_entry = ttk.Entry(left_panel, textvariable=self.avi_index_var)
        self.avi_index_entry.pack(fill=tk.X, pady=(0, 5))
        
        self.btn_reload = ttk.Button(left_panel, text="Reload / Re-Calibrate", command=self.on_reload)
        self.btn_reload.pack(fill=tk.X, pady=(0, 10))
        
        # Frame Number
        ttk.Label(left_panel, text="Frame Number:").pack(anchor="w")
        self.frame_var = tk.IntVar(value=1)
        self.frame_entry = ttk.Entry(left_panel, textvariable=self.frame_var)
        self.frame_entry.pack(fill=tk.X, pady=(0, 5))

        self.btn_recalc = ttk.Button(left_panel, text="Re-Calc H (Current Frame)", command=self.on_recalc_current)
        self.btn_recalc.pack(fill=tk.X, pady=(0, 10))
        
        # Checkboxes
        self.non_uniform_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(left_panel, text="Non-Uniform View", variable=self.non_uniform_var).pack(anchor="w")
        
        self.global_lowres_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_panel, text="Global Low Res (All)", variable=self.global_lowres_var).pack(anchor="w")
        
        ttk.Button(left_panel, text="Individual Cam Res Settings...", command=self.open_camera_settings).pack(fill=tk.X, pady=(2, 5))

        self.lowres_tint_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(left_panel, text="Low Res Mask (Tint)", variable=self.lowres_tint_var).pack(anchor="w", padx=(20, 0))

        ttk.Checkbutton(left_panel, text="Show Mask", variable=self.mask_enabled_var).pack(anchor="w", pady=(10, 0))
        ttk.Button(left_panel, text="Mask Settings...", command=self.open_mask_settings).pack(fill=tk.X, pady=(2, 5))

        # Projection Mode Combobox
        ttk.Label(left_panel, text="Projection Mode:").pack(anchor="w", pady=(10, 0))
        self.projection_var = tk.StringVar(value="spherical")
        self.projection_combo = ttk.Combobox(left_panel, textvariable=self.projection_var, values=["rectilinear", "spherical", "cylindrical"], state="readonly")
        self.projection_combo.pack(anchor="w", fill="x", pady=(2, 0))

        # Background Mode
        ttk.Label(left_panel, text="Background Mode:").pack(anchor="w", pady=(10, 0))
        self.bg_mode_var = tk.StringVar(value="white")
        self.bg_mode_combo = ttk.Combobox(left_panel, textvariable=self.bg_mode_var, values=["white", "transparent"], state="readonly")
        self.bg_mode_combo.pack(anchor="w", fill="x", pady=(2, 0))
        
        # Status Label
        self.status_var = tk.StringVar(value="Initializing...")
        ttk.Label(left_panel, textvariable=self.status_var, wraplength=180).pack(pady=20)
        
        # Buttons
        self.btn_render = ttk.Button(left_panel, text="渲染 / 预览", command=self.on_render, state=tk.DISABLED)
        self.btn_render.pack(fill=tk.X, pady=5)
        
        self.btn_save = ttk.Button(left_panel, text="另存为...", command=self.on_save, state=tk.DISABLED)
        self.btn_save.pack(fill=tk.X, pady=5)
        
        self.btn_quick_save = ttk.Button(left_panel, text="快速保存 (Output/)", command=self.on_quick_save, state=tk.DISABLED)
        self.btn_quick_save.pack(fill=tk.X, pady=5)
        self.btn_quick_save_stitched = ttk.Button(left_panel, text="Quick Save (Stitched)", command=self.on_quick_save_stitched, state=tk.DISABLED)
        self.btn_quick_save_stitched.pack(fill=tk.X, pady=5)
        
        # Right Panel (Preview)
        right_panel = ttk.Frame(main_frame, relief=tk.SUNKEN, borderwidth=1)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.canvas_area = tk.Canvas(right_panel, bg="#333")
        self.canvas_area.pack(fill=tk.BOTH, expand=True)
        
        self.current_image = None # To keep reference
        self.last_result_bgr = None
        
    def open_camera_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Camera High/Low Res Settings")
        win.geometry("500x400")
        
        frame = ttk.Frame(win)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.cam_buttons = {}
        
        for r in range(5):
            for c in range(5):
                cam_idx = r * 5 + c + 1
                state = self.manual_lowres_mask.get((r, c), None)
                
                text, color = self.get_state_visuals(state, cam_idx)
                
                btn = tk.Button(frame, text=text, bg=color, width=8, height=3,
                                command=lambda r=r, c=c: self.toggle_cam_state(r, c))
                btn.grid(row=r, column=c, padx=2, pady=2)
                self.cam_buttons[(r, c)] = btn
                
    def get_state_visuals(self, state, cam_idx):
        if state is None:
            return f"Cam {cam_idx}\nAuto", "#f0f0f0"
        elif state is True: # Low
            return f"Cam {cam_idx}\nLow", "#ffaaaa" # Reddish
        else: # False (High)
            return f"Cam {cam_idx}\nHigh", "#aaffaa" # Greenish

    def toggle_cam_state(self, r, c):
        curr = self.manual_lowres_mask.get((r, c), None)
        # Cycle: Auto (None) -> High (False) -> Low (True) -> Auto (None)
        if curr is None:
            new_state = False # High
        elif curr is False:
            new_state = True # Low
        else:
            new_state = None # Auto
            
        if new_state is None:
            if (r, c) in self.manual_lowres_mask:
                del self.manual_lowres_mask[(r, c)]
        else:
            self.manual_lowres_mask[(r, c)] = new_state
            
        cam_idx = r * 5 + c + 1
        text, color = self.get_state_visuals(new_state, cam_idx)
        if (r, c) in self.cam_buttons:
            self.cam_buttons[(r, c)].config(text=text, bg=color)

    def open_mask_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Mask Settings")
        win.geometry("520x480")

        frame = ttk.Frame(win)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        grid_frame = ttk.Frame(frame)
        grid_frame.pack()

        self.mask_buttons = {}
        for r in range(5):
            for c in range(5):
                cam_idx = r * 5 + c + 1
                state = self.manual_mask_map.get((r, c), False)
                text, color = self.get_mask_state_visuals(state, cam_idx)
                btn = tk.Button(
                    grid_frame,
                    text=text,
                    bg=color,
                    width=8,
                    height=3,
                    command=lambda r=r, c=c: self.toggle_mask_state(r, c)
                )
                btn.grid(row=r, column=c, padx=2, pady=2)
                self.mask_buttons[(r, c)] = btn

        controls = ttk.Frame(frame)
        controls.pack(fill=tk.X, pady=10)

        ttk.Label(controls, text="Mask Color:").pack(anchor="w")
        self.mask_color_btn = tk.Button(
            controls,
            text="Pick Color",
            bg=self._mask_color_hex(),
            command=self.choose_mask_color
        )
        self.mask_color_btn.pack(anchor="w", pady=(2, 8))

        ttk.Label(controls, text="Opacity (0-100):").pack(anchor="w")
        tk.Scale(
            controls,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            variable=self.mask_alpha_var
        ).pack(fill=tk.X)

    def _mask_color_hex(self):
        b, g, r = self.mask_color
        return f"#{r:02x}{g:02x}{b:02x}"

    def choose_mask_color(self):
        color = colorchooser.askcolor()
        if color and color[0] is not None:
            r, g, b = [int(v) for v in color[0]]
            self.mask_color = (b, g, r)
            if hasattr(self, "mask_color_btn"):
                self.mask_color_btn.config(bg=self._mask_color_hex())

    def get_mask_state_visuals(self, state, cam_idx):
        if state:
            return f"Cam {cam_idx}\nOn", "#aaffaa"
        return f"Cam {cam_idx}\nOff", "#f0f0f0"

    def toggle_mask_state(self, r, c):
        curr = self.manual_mask_map.get((r, c), False)
        new_state = not curr
        self.manual_mask_map[(r, c)] = new_state

        cam_idx = r * 5 + c + 1
        text, color = self.get_mask_state_visuals(new_state, cam_idx)
        if (r, c) in self.mask_buttons:
            self.mask_buttons[(r, c)].config(text=text, bg=color)
    def on_reload(self):
        try:
            idx = self.avi_index_var.get()
        except:
            idx = 0

        self.btn_render.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.DISABLED)
        self.btn_quick_save.config(state=tk.DISABLED)
        self.btn_quick_save_stitched.config(state=tk.DISABLED)
        self.last_result_bgr = None
        threading.Thread(target=self.run_calibration, args=(idx,), daemon=True).start()
    def run_calibration(self, avi_index=None, ref_frame=None):
        try:
            if avi_index is None:
                avi_index = 0

            self.engine.calibrate(progress_callback=self.update_status, avi_video_index=avi_index, ref_frame=ref_frame)
            self.root.after(0, self.on_calibration_done, ref_frame)
        except Exception as e:
            self.root.after(0, lambda err=e: messagebox.showerror("Error", str(err)))
            self.update_status(f"Error: {e}")
    def on_recalc_current(self):
        try:
            frame = self.frame_var.get()
            try:
                avi_idx = self.avi_index_var.get()
            except:
                avi_idx = 0

            self.btn_render.config(state=tk.DISABLED)
            self.btn_save.config(state=tk.DISABLED)
            self.btn_quick_save.config(state=tk.DISABLED)
            self.btn_quick_save_stitched.config(state=tk.DISABLED)
            self.last_result_bgr = None

            threading.Thread(target=self.run_calibration, args=(avi_idx, frame), daemon=True).start()

        except Exception as e:
            messagebox.showerror("Error", str(e))
    def update_status(self, text):
        self.status_var.set(text)
    def on_calibration_done(self, ref_frame=None):
        self.status_var.set("Ready")
        self.btn_render.config(state=tk.NORMAL)
        # Set frame range limit based on tasks
        if self.engine.tasks:
            min_f = min(self.engine.tasks)
            max_f = max(self.engine.tasks)
            if ref_frame is not None and ref_frame in self.engine.tasks:
                self.frame_var.set(ref_frame)
            else:
                self.frame_var.set(min_f)
            self.status_var.set(f"Ready. Frames: {min_f}-{max_f}")
    def on_render(self):
        frame = self.frame_var.get()
        if frame not in self.engine.tasks:
            messagebox.showwarning("Invalid Frame", f"Frame {frame} is not in valid task list.")
            return

        self.status_var.set("Rendering...")
        self.root.update_idletasks()

        try:
            res_bgr = self.engine.render_frame(
                frame,
                self.non_uniform_var.get(),
                self.lowres_tint_var.get(),
                self.projection_var.get(),
                manual_mask_map=self.manual_mask_map,
                mask_color=self.mask_color,
                mask_alpha=self.mask_alpha_var.get() / 100.0,
                mask_enabled=self.mask_enabled_var.get(),
                global_lowres=self.global_lowres_var.get(),
                manual_lowres_mask=self.manual_lowres_mask,
                background_mode=self.bg_mode_var.get()
            )
            self.last_result_bgr = res_bgr
            self.show_image(res_bgr)
            self.status_var.set("Render Done")
            self.btn_save.config(state=tk.NORMAL)
            self.btn_quick_save.config(state=tk.NORMAL)
            self.btn_quick_save_stitched.config(state=tk.NORMAL)
        except Exception as e:
            self.status_var.set(f"Render Error: {e}")
            print(e)

    def show_image(self, bgr_img):
        # Convert BGR to RGB
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        h, w = rgb_img.shape[:2]

        # Resize to fit canvas
        canvas_w = self.canvas_area.winfo_width()
        canvas_h = self.canvas_area.winfo_height()

        if canvas_w > 10 and canvas_h > 10:
            scale = min(canvas_w/w, canvas_h/h)
            new_w, new_h = int(w*scale), int(h*scale)
            rgb_img = cv2.resize(rgb_img, (new_w, new_h))

        pil_img = Image.fromarray(rgb_img)
        self.current_image = ImageTk.PhotoImage(pil_img)

        self.canvas_area.delete("all")
        # Center image
        x_center = canvas_w // 2
        y_center = canvas_h // 2
        self.canvas_area.create_image(x_center, y_center, image=self.current_image, anchor=tk.CENTER)

    def on_save(self):
        # We need to re-render to get individual warps
        frame = self.frame_var.get()

        self.status_var.set("Saving with individual warps...")
        self.root.update_idletasks()

        try:
            bg_mode = self.bg_mode_var.get()
            return_alpha = (bg_mode == "transparent")
            res = self.engine.render_frame(
                frame,
                self.non_uniform_var.get(),
                self.lowres_tint_var.get(),
                self.projection_var.get(),
                manual_mask_map=self.manual_mask_map,
                mask_color=self.mask_color,
                mask_alpha=self.mask_alpha_var.get() / 100.0,
                mask_enabled=self.mask_enabled_var.get(),
                global_lowres=self.global_lowres_var.get(),
                manual_lowres_mask=self.manual_lowres_mask,
                return_individual_warps=True,
                background_mode=bg_mode,
                return_alpha=return_alpha
            )
            if return_alpha:
                res_bgr, res_bgra, warps = res
            else:
                res_bgr, warps = res
        except Exception as e:
            messagebox.showerror("Error", f"Render failed: {e}")
            return

        if res_bgr is None:
            return

        default_name = f"stitched_frame_{frame:04d}.jpg"
        filename = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            initialfile=default_name,
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")]
        )
        if filename:
            _, ext = os.path.splitext(filename)
            ext = ext.lower()
            if bg_mode == "transparent" and ext == ".png" and return_alpha:
                cv2.imwrite(filename, res_bgra)
            else:
                cv2.imwrite(filename, res_bgr)

            # Save warps
            dirname, basename = os.path.split(filename)
            name, ext = os.path.splitext(basename)

            for cam_idx, warp_img in warps.items():
                warp_filename = os.path.join(dirname, f"{name}_cam{cam_idx}{ext}")
                cv2.imwrite(warp_filename, warp_img)

            self.status_var.set(f"Saved ({bg_mode}): {basename} + {len(warps)} warped images")

    def on_quick_save(self):
        # We need to re-render to get individual warps
        frame = self.frame_var.get()

        self.status_var.set("Saving with individual warps...")
        self.root.update_idletasks()

        try:
            bg_mode = self.bg_mode_var.get()
            return_alpha = (bg_mode == "transparent")
            res = self.engine.render_frame(
                frame,
                self.non_uniform_var.get(),
                self.lowres_tint_var.get(),
                self.projection_var.get(),
                manual_mask_map=self.manual_mask_map,
                mask_color=self.mask_color,
                mask_alpha=self.mask_alpha_var.get() / 100.0,
                mask_enabled=self.mask_enabled_var.get(),
                global_lowres=self.global_lowres_var.get(),
                manual_lowres_mask=self.manual_lowres_mask,
                return_individual_warps=True,
                return_raw_frames=True,
                background_mode=bg_mode,
                return_alpha=return_alpha
            )
            if return_alpha:
                res_bgr, res_bgra, warps, raws = res
            else:
                res_bgr, warps, raws = res
        except Exception as e:
            messagebox.showerror("Error", f"Render failed: {e}")
            return

        if res_bgr is None:
            return

        # Save to ./Output_Frames/<timestamp> in current working directory
        base_output_dir = os.path.join(os.getcwd(), "Output_Frames")
        os.makedirs(base_output_dir, exist_ok=True)
        time_dir = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(base_output_dir, time_dir)
        os.makedirs(output_dir, exist_ok=True)

        ext = ".png" if bg_mode == "transparent" else ".jpg"
        filename = os.path.join(output_dir, f"stitched_frame_{frame:04d}{ext}")

        if bg_mode == "transparent" and return_alpha:
            cv2.imwrite(filename, res_bgra)
        else:
            cv2.imwrite(filename, res_bgr)

        # Save warps
        dirname, basename = os.path.split(filename)
        name, ext = os.path.splitext(basename)

        for cam_idx, warp_img in warps.items():
            warp_filename = os.path.join(dirname, f"{name}_cam{cam_idx}{ext}")
            cv2.imwrite(warp_filename, warp_img)

        # Save raw frames
        for cam_idx, raw_img in raws.items():
            raw_filename = os.path.join(dirname, f"{name}_raw_cam{cam_idx}{ext}")
            cv2.imwrite(raw_filename, raw_img)

        self.status_var.set(f"Quick saved ({bg_mode}): {len(warps) + len(raws) + 1} files")
        # Flash visual feedback in status label
        self.root.after(3000, lambda: self.status_var.set("Ready"))

    def on_quick_save_stitched(self):
        # Save only the current stitched result (no warps/raws)
        if self.last_result_bgr is None:
            messagebox.showwarning("No Render", "Please render a frame first.")
            return

        frame = self.frame_var.get()
        bg_mode = self.bg_mode_var.get()

        # Save to ./Output_Frames/<timestamp> in current working directory
        base_output_dir = os.path.join(os.getcwd(), "Output_Frames")
        os.makedirs(base_output_dir, exist_ok=True)
        time_dir = time.strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(base_output_dir, time_dir)
        os.makedirs(output_dir, exist_ok=True)

        ext = ".png" if bg_mode == "transparent" else ".jpg"
        filename = os.path.join(output_dir, f"stitched_frame_{frame:04d}{ext}")

        if bg_mode == "transparent":
            res = self.engine.render_frame(
                frame,
                self.non_uniform_var.get(),
                self.lowres_tint_var.get(),
                self.projection_var.get(),
                manual_mask_map=self.manual_mask_map,
                mask_color=self.mask_color,
                mask_alpha=self.mask_alpha_var.get() / 100.0,
                mask_enabled=self.mask_enabled_var.get(),
                global_lowres=self.global_lowres_var.get(),
                manual_lowres_mask=self.manual_lowres_mask,
                background_mode=bg_mode,
                return_alpha=True
            )
            res_bgr, res_bgra = res
            cv2.imwrite(filename, res_bgra)
        else:
            cv2.imwrite(filename, self.last_result_bgr)

        self.status_var.set(f"Quick saved ({bg_mode}): stitched only")
        self.root.after(3000, lambda: self.status_var.set("Ready"))

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1200x800")
    app = StitcherApp(root)
    root.mainloop()
