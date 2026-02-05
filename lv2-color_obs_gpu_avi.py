print("[*] 启动中...", flush=True)
import cv2
import numpy as np
import os
import time
import re
import gc
import threading
try:
    import torch
    import torch.nn.functional as F
except Exception as e:
    torch = None
    F = None
    print(f"[!] 导入 torch 失败: {e}", flush=True)
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import sys

# D:\venv_pytorch\Scripts\python.exe e:\data\12-29\1-26\lv2-color_obs_gpu.py

# ================= 配置区 (保持与原版一致) =================
cv2.setNumThreads(0) # 防止 OpenCV 多线程与 ThreadPoolExecutor 冲突
DEBUG_VIEW = False           
DEBUG_DISPLAY_HEIGHT = 800  

ROOT_DIR = 'E:\\data\\2025-11-28'
SAVE_PATH = 'result_gpu_test2.mp4' 
FPS = 20
FRAME_SKIP = 1
FRAME_RANGE = (1, 900)  

SUBFOLDER_INDEX = 0  
AVI_VIDEO_INDEX = 1 # 手动设置跑第几个 AVI 视频 (所有相机统一)

# --- [低清区域染色配置] ---
ENABLE_LOWRES_TINT = False        
LOWRES_TINT_COLOR = (0, 0, 255)  
LOWRES_TINT_ALPHA = 0.20          

# --- [外部清晰度/检测控制] ---
ENABLE_EXTERNAL_QUALITY_CONFIG = False   
EXTERNAL_CONFIG_DIR = 'E:\\data\\12-29_avi\\npy' 
DRAW_DETECTION_BOXES = True             

# --- [现有功能开关] ---
ENABLE_SPHERICAL_PROJECTION = True     
DRAW_SOURCE_BORDERS = True 

# --- [非均匀成像] ---
NON_UNIFORM_VIEW = False              
DOWNSAMPLE_RATIO = 8                 
LOWRES_CAMERAS_DEMO = [(r, c) for r in range(5) for c in range(5)] 

# --- [暗角矫正参数] ---
ENABLE_VIGNETTING_CORR = True
VIG_K1 = 1.51
VIG_K2 = 1.22

# --- [曝光平衡参数] ---
ENABLE_EXPOSURE_COMPENSATION = True 
WEIGHT_EPSILON = 10.0  

# 相机参数
FOCAL_LENGTH_MM = 10.0
PIXEL_SIZE_UM = 3.45
RAW_WIDTH = 1440
RAW_HEIGHT = 1080
DTYPE = np.uint8
F_PIX = (FOCAL_LENGTH_MM * 1000) / PIXEL_SIZE_UM 

GRID_ROWS = 5
GRID_COLS = 5
CENTER_IDX = (GRID_ROWS // 2) * GRID_COLS + (GRID_COLS // 2) + 1

# 拼接算法核心配置
ORB_N_FEATURES = 2000
BASE_FAST_THRESHOLD = 20
MIN_INLIER_COUNT = 25
UNIFORM_GRID_ROWS = 8
UNIFORM_GRID_COLS = 8
MAX_KEYPOINTS_PER_CELL = 50
MIN_KEYPOINTS_PER_CELL = 30

CAM_OFFSETS = [0] * 25 
# GPU 版本不需要 CORES 配置，但可以配置 IO 线程数
IO_THREADS = 8

# ==============================================================================
# 辅助函数
# ==============================================================================

def load_external_quality_config(config_dir):
    """读取 .npy 配置文件"""
    print(f"[*] 正在加载外部检测数据 (NPY): {config_dir}")
    quality_map = {}
    if not os.path.exists(config_dir):
        return {}
    for r in range(1, 6):
        for c in range(1, 6):
            cam_idx = (r-1) * 5 + (c-1) + 1
            filename = f"Camera{r}-{c}.npy"
            file_path = os.path.join(config_dir, filename)
            if os.path.exists(file_path):
                try:
                    data = np.load(file_path, allow_pickle=True)
                    quality_map[cam_idx] = data
                except Exception as e:
                    print(f"[!] 加载 {filename} 失败: {e}")
    return quality_map

def get_lowres_flag(r, c, frame_num, quality_map):
    cam_idx = r * 5 + c + 1
    if ENABLE_EXTERNAL_QUALITY_CONFIG and quality_map is not None:
        if cam_idx in quality_map:
            det_data = quality_map[cam_idx]
            # npy 数据从第 1 帧开始存(data[0]是Frame 1)，所以索引需减 1
            idx = frame_num - 1
            if 0 <= idx < len(det_data):
                if len(det_data[idx]) > 0: 
                    return False
    if not NON_UNIFORM_VIEW: return False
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

# ==============================================================================
# 算法核心
# ==============================================================================

def generate_vignetting_gain_map(width, height, k1, k2):
    cx, cy = width / 2.0, height / 2.0                                                                                        
    x = np.arange(width, dtype=np.float32) 
    y = np.arange(height, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    dist_sq = (xv - cx)**2 + (yv - cy)**2
    max_dist_sq = cx**2 + cy**2
    r_sq = dist_sq / max_dist_sq
    gain_map = 1.0 + (k1 * r_sq) + (k2 * np.power(r_sq, 3.0))
    # 预先应用 1/2.2 指数
    gain_map_corrected = np.power(gain_map, 1.0 / 2.2)
    return np.dstack([gain_map_corrected] * 3).astype(np.float32)

def calculate_gain_compensations(images, final_transforms, stitched_bboxes, canvas_size):
    if not ENABLE_EXPOSURE_COMPENSATION: return {i: 1.0 for i in images.keys()}
    gains = {CENTER_IDX: 1.0}; queue = deque([CENTER_IDX]); visited = {CENTER_IDX}
    warped_cache = {}
    
    # 这里的 apply_vignetting_correction 仅用于增益计算，使用 CPU 版本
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

def calculate_single_homography(img_template, img_source):
    # 保持原版 SIFT + MAGSAC 逻辑
    # print(f"[Debug] 计算单应性矩阵...", flush=True)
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
        threshold = max(8, globals().get('MIN_INLIER_COUNT', 10))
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

def generate_map_storage(images, final_transforms, stitched_bboxes, canvas_size):
    map_storage = {}
    cx, cy = canvas_size[0] / 2.0, canvas_size[1] / 2.0
    for i, bbox in stitched_bboxes.items():
        G_prime = final_transforms[i]; x_min, y_min, w_roi, h_roi = bbox
        G_inv = np.linalg.inv(G_prime)
        mx, my = np.meshgrid(np.arange(x_min, x_min+w_roi), np.arange(y_min, y_min+h_roi))
        mx, my = mx.astype(np.float32), my.astype(np.float32)
        if ENABLE_SPHERICAL_PROJECTION:
            dx, dy = mx - cx, my - cy
            r_sph = np.maximum(np.sqrt(dx*dx + dy*dy), 1e-5)
            theta = np.clip(r_sph / F_PIX, 0, 1.48)
            scale = np.tan(theta) / theta
            mx, my = cx + dx*scale, cy + dy*scale
        
        src_pts = cv2.perspectiveTransform(np.stack((mx, my), axis=2).reshape(-1, 1, 2), G_inv)
        m_x, m_y = src_pts[:, 0, 0].reshape(h_roi, w_roi).astype(np.float32), src_pts[:, 0, 1].reshape(h_roi, w_roi).astype(np.float32)
        
        # 计算权重 (CPU)
        m1, m2 = cv2.convertMaps(m_x, m_y, cv2.CV_16SC2)
        mask_src = np.full((RAW_HEIGHT, RAW_WIDTH), 255, dtype=np.uint8)
        warped_mask = cv2.remap(mask_src, m1, m2, cv2.INTER_LINEAR)
        weight = warped_mask.astype(np.float32) / 255.0
        weight[weight < 0.05] = 0
        
        # 存储 float32 的 map_x, map_y 供 GPU 转换使用
        map_storage[i] = {'bbox': bbox, 'map_x': m_x, 'map_y': m_y, 'weight': weight}
    return map_storage

def build_maps_and_get_tasks(grid_paths):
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
            print(f"[*] 检测到 AVI 文件，启用 AVI 模式 (Index: {AVI_VIDEO_INDEX})")

    if use_avi:
        for r in range(5):
            for c in range(5):
                path = grid_paths[r][c]
                if path and os.path.exists(path):
                    avis = sorted([f for f in os.listdir(path) if f.lower().endswith('.avi')])
                    if AVI_VIDEO_INDEX < len(avis):
                        avi_name = avis[AVI_VIDEO_INDEX]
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
                        print(f"[!] {path} 中没有足够的 AVI 文件 (需要 index {AVI_VIDEO_INDEX})")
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

    if FRAME_RANGE: ref_f = [f for f in ref_f if FRAME_RANGE[0] <= f <= FRAME_RANGE[1]]
    valid = [f for f in ref_f if all((f+CAM_OFFSETS[r*5+c]) in camera_maps[r][c] for r in range(5) for c in range(5))]
    return valid, camera_maps

# ==============================================================================
# GPU Stitcher Class
# ==============================================================================

class GpuStitcher:
    def __init__(self, map_storage, canvas_size, vig_map, gain_scalars, quality_map, transforms):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[*] GpuStitcher initialized on {self.device}")
        
        self.canvas_size = canvas_size # (w, h)
        self.quality_map = quality_map
        self.transforms = transforms
        
        # 1. 预处理 Vignetting Map
        if vig_map is not None:
            # (H, W, 3) -> (1, 3, H, W)
            vig = torch.from_numpy(vig_map).permute(2, 0, 1).unsqueeze(0)
            self.vig_map = vig.to(self.device)
        else:
            self.vig_map = None
            
        # 2. 预处理 Gain Scalars
        self.gain_scalars = gain_scalars
        
        # 3. 预处理 Maps -> Grid (N, H, W, 2) normalized to [-1, 1]
        # map_storage[i]['map_x'] is pixel coords in src image (RAW_WIDTH, RAW_HEIGHT)
        self.cam_resources = {}
        
        for i, item in map_storage.items():
            bbox = item['bbox'] # x, y, w, h
            m_x = item['map_x'] # (h, w)
            m_y = item['map_y'] # (h, w)
            weight = item['weight'] # (h, w)
            
            h_roi, w_roi = m_x.shape
            
            # Normalize to [-1, 1] for grid_sample with align_corners=False
            # grid_x = 2 * (x + 0.5) / W - 1
            grid_x = 2.0 * (m_x + 0.5) / RAW_WIDTH - 1.0
            grid_y = 2.0 * (m_y + 0.5) / RAW_HEIGHT - 1.0
            
            # Stack to (1, H, W, 2)
            grid = np.stack((grid_x, grid_y), axis=2).astype(np.float32)
            grid_tensor = torch.from_numpy(grid).unsqueeze(0).to(self.device)
            
            # Weight to (1, 1, H, W)
            weight_tensor = torch.from_numpy(weight).unsqueeze(0).unsqueeze(0).to(self.device)
            
            self.cam_resources[i] = {
                'bbox': bbox,
                'grid': grid_tensor,
                'weight': weight_tensor
            }
            
        # 4. 预分配 Canvas buffers (Float32)
        # Numerator: (1, 3, H_canvas, W_canvas)
        # Denominator: (1, 1, H_canvas, W_canvas)
        self.h_canv, self.w_canv = canvas_size[1], canvas_size[0]
        
        # 预分配一些常量张量
        self.lowres_tint_color = torch.tensor(LOWRES_TINT_COLOR, device=self.device).view(1, 3, 1, 1)
        self.lowres_tint_alpha = LOWRES_TINT_ALPHA
        
        # 5. Precompute Source Borders
        self.source_borders_cache = {}
        if DRAW_SOURCE_BORDERS:
            cx_s, cy_s = self.w_canv / 2.0, self.h_canv / 2.0
            pts = np.array([[0, 0], [RAW_WIDTH, 0], [RAW_WIDTH, RAW_HEIGHT], [0, RAW_HEIGHT]], dtype=np.float32).reshape(-1, 1, 2)
            
            for i, H_mat in self.transforms.items():
                trans_pts = cv2.perspectiveTransform(pts, H_mat).reshape(-1, 2)
                if ENABLE_SPHERICAL_PROJECTION:
                    dx = trans_pts[:, 0] - cx_s
                    dy = trans_pts[:, 1] - cy_s
                    r_planar = np.sqrt(dx*dx + dy*dy)
                    r_planar = np.maximum(r_planar, 1e-5)
                    theta = np.arctan(r_planar / F_PIX)
                    r_sph = F_PIX * theta
                    scale_factor = r_sph / r_planar
                    trans_pts[:, 0] = cx_s + dx * scale_factor
                    trans_pts[:, 1] = cy_s + dy * scale_factor
                self.source_borders_cache[i] = trans_pts.astype(np.int32).reshape(-1, 1, 2)

    def process_frame(self, ref_frame_num, images_dict):
        """
        images_dict: { cam_idx: numpy_image_bgr }
        """
        # 重置累加器
        numerator = torch.zeros((1, 3, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        denominator = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        
        lowres_accum = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        highres_accum = torch.zeros((1, 1, self.h_canv, self.w_canv), device=self.device, dtype=torch.float32)
        
        cx_s, cy_s = self.w_canv / 2.0, self.h_canv / 2.0
        
        # --- Pre-calculate Global Detection Boxes ---
        canvas_boxes = [] 
        global_detection_rects = []
        if self.quality_map:
             for r_q in range(GRID_ROWS):
                for c_q in range(GRID_COLS):
                    c_idx_q = r_q * GRID_COLS + c_q + 1
                    t_frame_num = ref_frame_num + CAM_OFFSETS[r_q * 5 + c_q]
                    idx = t_frame_num - 1
                    
                    if c_idx_q in self.quality_map:
                        det_data = self.quality_map[c_idx_q]
                        if 0 <= idx < len(det_data):
                            boxes = det_data[idx]
                            if len(boxes) > 0 and c_idx_q in self.transforms:
                                H_mat = self.transforms[c_idx_q]
                                for b in boxes:
                                    pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float32).reshape(-1, 1, 2)
                                    trans_pts = cv2.perspectiveTransform(pts, H_mat).reshape(-1, 2)
                                    if ENABLE_SPHERICAL_PROJECTION:
                                        dx = trans_pts[:, 0] - cx_s
                                        dy = trans_pts[:, 1] - cy_s
                                        r_planar = np.sqrt(dx*dx + dy*dy)
                                        r_planar = np.maximum(r_planar, 1e-5)
                                        theta = np.arctan(r_planar / F_PIX)
                                        r_sph = F_PIX * theta
                                        scale_factor = r_sph / r_planar
                                        trans_pts[:, 0] = cx_s + dx * scale_factor
                                        trans_pts[:, 1] = cy_s + dy * scale_factor
                                    
                                    poly = trans_pts.astype(np.int32).reshape(-1, 1, 2)
                                    if DRAW_DETECTION_BOXES:
                                        canvas_boxes.append(poly)
                                    
                                    bx, by, bw, bh = cv2.boundingRect(poly)
                                    global_detection_rects.append((bx, by, bw, bh))

        source_borders_to_draw = []

        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                cam_idx = r * GRID_COLS + c + 1
                if cam_idx not in self.cam_resources: continue
                
                # Check if we have image
                if cam_idx not in images_dict or images_dict[cam_idx] is None:
                    continue
                
                img_np = images_dict[cam_idx]
                target_frame_num = ref_frame_num + CAM_OFFSETS[r * 5 + c]
                is_low = get_lowres_flag(r, c, target_frame_num, self.quality_map)
                
                # Override is_low if overlap with global detections
                if is_low and global_detection_rects:
                    c_bbox = self.cam_resources[cam_idx]['bbox']
                    cx, cy, cw, ch = c_bbox
                    for (gx, gy, gw, gh) in global_detection_rects:
                        ix = max(cx, gx)
                        iy = max(cy, gy)
                        iw = min(cx + cw, gx + gw) - ix
                        ih = min(cy + ch, gy + gh) - iy
                        if iw > 0 and ih > 0:
                            is_low = False
                            break
                
                # Upload Image: (H, W, 3) -> (1, 3, H, W) float32
                img_tensor = torch.from_numpy(img_np).to(self.device).permute(2, 0, 1).unsqueeze(0).float()
                
                # 1. Vignetting
                if ENABLE_VIGNETTING_CORR and self.vig_map is not None:
                    img_tensor = img_tensor * self.vig_map
                    img_tensor = torch.clamp(img_tensor, 0, 255)
                    
                # 2. Gain
                if self.gain_scalars and cam_idx in self.gain_scalars:
                    img_tensor = img_tensor * self.gain_scalars[cam_idx]
                    img_tensor = torch.clamp(img_tensor, 0, 255)
                    
                # 3. Low Res Simulation
                if is_low:
                    # Resize down (simulate low res sensor)
                    # mode='area' for downsampling
                    img_tensor = F.interpolate(img_tensor, scale_factor=1.0/DOWNSAMPLE_RATIO, mode='area')
                    # Optimization: Use small tensor directly for grid_sample (requires align_corners=False)
                    
                # 4. Remap (Grid Sample)
                res = self.cam_resources[cam_idx]
                grid = res['grid']
                weight = res['weight']
                bbox = res['bbox'] # x, y, w, h
                
                # mode='bilinear' for high res, 'nearest' for low res?
                # Original: interp_mode = cv2.INTER_NEAREST if is_low else cv2.INTER_LINEAR
                sample_mode = 'nearest' if is_low else 'bilinear'
                
                # grid_sample expects (N, C, H, W) input and (N, H_out, W_out, 2) grid
                warped = F.grid_sample(img_tensor, grid, mode=sample_mode, padding_mode='zeros', align_corners=False)
                
                # 5. Accumulate
                x, y, w, h = bbox
                
                fusion_scale = 0.01 if is_low else 1.0
                
                # Add to accumulators using slicing
                # numerator[:, :, y:y+h, x:x+w] += warped * fusion_scale
                # BUT: we need to handle overlapping regions. 
                # PyTorch tensor slicing works in-place.
                
                # Using slices
                roi_num = numerator[:, :, y:y+h, x:x+w]
                roi_den = denominator[:, :, y:y+h, x:x+w]
                
                # Check shapes match (sometimes bbox might be slightly off due to rounding?)
                # Actually bbox comes from map_storage generation, so it should match grid size.
                
                numerator[:, :, y:y+h, x:x+w] = roi_num + warped * fusion_scale
                denominator[:, :, y:y+h, x:x+w] = roi_den + weight * fusion_scale
                
                if is_low:
                    lowres_accum[:, :, y:y+h, x:x+w] += weight
                else:
                    highres_accum[:, :, y:y+h, x:x+w] += weight
                    
                # Collect Source Border
                if DRAW_SOURCE_BORDERS and cam_idx in self.source_borders_cache:
                    source_borders_to_draw.append(self.source_borders_cache[cam_idx])
                    

                                
        # Divide
        final_canvas = numerator / torch.clamp(denominator, min=1e-6)
        final_canvas = torch.clamp(final_canvas, 0, 255)
        
        # Lowres Tint
        if ENABLE_LOWRES_TINT:
            final_tint_mask = torch.clamp(lowres_accum, 0, 1.0)
            # if any > 0.01
            if final_tint_mask.max() > 0.01:
                # alpha_map: (1, 3, H, W)
                alpha_map = final_tint_mask.repeat(1, 3, 1, 1) * self.lowres_tint_alpha
                
                # blend
                # final = final * (1 - alpha) + color * alpha
                final_canvas = final_canvas * (1.0 - alpha_map) + self.lowres_tint_color * alpha_map
                final_canvas = torch.clamp(final_canvas, 0, 255)

        # Download to CPU
        # (1, 3, H, W) -> (H, W, 3)
        res_np = final_canvas.squeeze(0).permute(1, 2, 0).byte().cpu().numpy()
        # 必须转为 contiguous array，否则 cv2.polylines 会报错
        res_np = np.ascontiguousarray(res_np)
        
        # Draw Source Borders (Faint)
        if DRAW_SOURCE_BORDERS and source_borders_to_draw:
            # Use a light gray color (200, 200, 200) and thickness 1 for faint look
            cv2.polylines(res_np, source_borders_to_draw, True, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Draw boxes (CPU)
        if DRAW_DETECTION_BOXES and canvas_boxes:
            for poly in canvas_boxes:
                cv2.polylines(res_np, [poly], True, (0, 255, 0), 2)
                
        return res_np

# ==============================================================================
# Main
# ==============================================================================

def main():
    print(f"[*] 初始化 GPU 版本...", flush=True)
    start_time = time.time()
    
    external_quality_map = load_external_quality_config(EXTERNAL_CONFIG_DIR) if ENABLE_EXTERNAL_QUALITY_CONFIG else None
    
    grid_paths = [[get_target_folder(os.path.join(ROOT_DIR, f"Camera{r}-{c}"), SUBFOLDER_INDEX) for c in range(1,6)] for r in range(1,6)]
    tasks, camera_maps = build_maps_and_get_tasks(grid_paths)
    
    if not tasks: 
        return print("[-] 无有效任务", flush=True)
    
    # ------------------- 预计算阶段 -------------------
    print("[*] 正在计算标定参数 (CPU)...", flush=True)
    t0 = time.time()
    calib_images = {}
    calib_ref = tasks[len(tasks)//2]
    print(f"[*] 加载标定参考帧: {calib_ref}", flush=True)
    for r in range(5):
        for c in range(5):
            idx = r*5+c+1
            name = camera_maps[r][c].get(calib_ref + CAM_OFFSETS[idx-1])
            if name: 
                calib_images[idx] = load_image_file(os.path.join(grid_paths[r][c], name), RAW_WIDTH, RAW_HEIGHT, DTYPE)
    print(f"[*] 标定图片加载完毕, 耗时: {time.time()-t0:.2f}s", flush=True)

    homographies = {}
    print("[*] 开始计算 SIFT 特征匹配...", flush=True)
    for r in range(5):
        for c in range(5):
            idx = r*5+c+1
            if c < 4: 
                # print(f"  -> Match {idx} & {idx+1}", flush=True)
                H = calculate_single_homography(calib_images[idx], calib_images[idx+1])
                if H is not None: homographies[(idx, idx+1)] = H
            if r < 4: 
                # print(f"  -> Match {idx} & {idx+5}", flush=True)
                H = calculate_single_homography(calib_images[idx], calib_images[idx+5])
                if H is not None: homographies[(idx, idx+5)] = H
    
    print(f"[*] 标定参数计算完毕, 耗时: {time.time()-t0:.2f}s", flush=True)

    final_transforms, canvas_size, stitched_bboxes = calculate_global_transforms(homographies, calib_images, CENTER_IDX)
    print(f"[*] 全局变换计算完毕. 画布大小: {canvas_size}", flush=True)
    
    print("[*] 生成映射表 (CPU)...", flush=True)
    t1 = time.time()
    map_storage = generate_map_storage(calib_images, final_transforms, stitched_bboxes, canvas_size)
    print(f"[*] 映射表生成完毕, 耗时: {time.time()-t1:.2f}s", flush=True)
    
    vig_map = generate_vignetting_gain_map(RAW_WIDTH, RAW_HEIGHT, VIG_K1, VIG_K2) if ENABLE_VIGNETTING_CORR else None
    print("[*] 计算增益补偿...", flush=True)
    gain_scalars = calculate_gain_compensations(calib_images, final_transforms, stitched_bboxes, canvas_size)
    print("[*] 增益补偿计算完毕", flush=True)
    
    # ------------------- 初始化 GPU Stitcher -------------------
    use_gpu = torch is not None and torch.cuda.is_available()
    print(f"[*] Torch: {torch.__version__ if torch is not None else 'None'} | CUDA: {getattr(torch.version, 'cuda', None) if torch is not None else 'None'} | is_available: {torch.cuda.is_available() if torch is not None else False}", flush=True)
    if torch is not None and not torch.cuda.is_available():
        print("[!] 检测到 torch 但未发现可用 GPU (CUDA)，将使用 CPU OpenCV 模式", flush=True)
    stitcher = None
    if use_gpu:
        try:
            print(f"[*] CUDA 设备: {torch.cuda.get_device_name(0)}", flush=True)
        except Exception:
            pass
        try:
            print("[*] 初始化 GPU Stitcher...", flush=True)
            stitcher = GpuStitcher(map_storage, canvas_size, vig_map, gain_scalars, external_quality_map, final_transforms)
        except Exception as e:
            print(f"[!] GPU 初始化失败: {e}", flush=True)
            use_gpu = False
    if not use_gpu:
        print("[*] 跳过 GPU，使用 CPU 处理", flush=True)
        precomputed_maps = {}
        precomputed_borders = {}
        if DRAW_SOURCE_BORDERS:
             pts = np.array([[0, 0], [RAW_WIDTH, 0], [RAW_WIDTH, RAW_HEIGHT], [0, RAW_HEIGHT]], dtype=np.float32).reshape(-1, 1, 2)
             cx_s, cy_s = canvas_size[0] / 2.0, canvas_size[1] / 2.0
             for i, H_mat in final_transforms.items():
                 trans_pts = cv2.perspectiveTransform(pts, H_mat).reshape(-1, 2)
                 if ENABLE_SPHERICAL_PROJECTION:
                     dx = trans_pts[:, 0] - cx_s
                     dy = trans_pts[:, 1] - cy_s
                     r_planar = np.sqrt(dx*dx + dy*dy)
                     r_planar = np.maximum(r_planar, 1e-5)
                     theta = np.arctan(r_planar / F_PIX)
                     r_sph = F_PIX * theta
                     scale_factor = r_sph / r_planar
                     trans_pts[:, 0] = cx_s + dx * scale_factor
                     trans_pts[:, 1] = cy_s + dy * scale_factor
                 precomputed_borders[i] = trans_pts.astype(np.int32).reshape(-1, 1, 2)

        for i, item in map_storage.items():
            m1, m2 = cv2.convertMaps(item['map_x'].astype(np.float32), item['map_y'].astype(np.float32), cv2.CV_16SC2)
            precomputed_maps[i] = (m1, m2)
    
    # ------------------- 处理循环 -------------------
    print(f"[*] 开始处理 {len(tasks)} 帧 | 画布尺寸: {canvas_size}", flush=True)
    
    out = cv2.VideoWriter(SAVE_PATH, cv2.VideoWriter_fourcc(*'mp4v'), FPS, canvas_size)
    print(f"[*] VideoWriter 初始化完毕: {SAVE_PATH}", flush=True)
    if not out.isOpened():
        print("[-] VideoWriter 打开失败", flush=True)
        return
    
    # 使用 ThreadPoolExecutor 并行加载图片
    # 限制并发数以防内存溢出 (OOM)
    # 每个 Batch (25张图) 约 100MB+，限制队列长度为 2 * IO_THREADS
    io_pool = ThreadPoolExecutor(max_workers=IO_THREADS)
    max_pending_futures = IO_THREADS * 2
    
    def load_batch(ref_frame_num):
        batch_images = {}
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                idx = r * GRID_COLS + c + 1
                target_frame_num = ref_frame_num + CAM_OFFSETS[r * 5 + c]
                filename = camera_maps[r][c].get(target_frame_num)
                path = grid_paths[r][c]
                if filename and path:
                    img = load_image_file(os.path.join(path, filename), RAW_WIDTH, RAW_HEIGHT, DTYPE)
                    if img is not None:
                        batch_images[idx] = img
        return ref_frame_num, batch_images

    try:
        future_queue = deque()
        
        # 初始填充队列
        num_initial = min(max_pending_futures, len(tasks))
        for i in range(num_initial):
            fut = io_pool.submit(load_batch, tasks[i])
            future_queue.append(fut)
            
        next_task_idx = num_initial
        
        for i in range(len(tasks)):
            # 获取下一个有序结果 (阻塞等待)
            if not future_queue: break
            
            # print(f"[Debug] Waiting for frame {tasks[i]}...", flush=True)
            fut = future_queue.popleft()
            try:
                # Add timeout to detect deadlocks
                frame_num, images = fut.result(timeout=30) 
            except Exception as e:
                print(f"[!] Error getting result for task {i}: {e}")
                continue

            # print(f"[Debug] Got frame {frame_num}, uploading to GPU...", flush=True)
            
            # 提交新任务
            if next_task_idx < len(tasks):
                new_fut = io_pool.submit(load_batch, tasks[next_task_idx])
                future_queue.append(new_fut)
                next_task_idx += 1
            
            t0_frame = time.time()
            if use_gpu:
                res = stitcher.process_frame(frame_num, images)
            else:
                h_canv, w_canv = canvas_size[1], canvas_size[0]
                numerator = np.zeros((h_canv, w_canv, 3), dtype=np.float32)
                denominator = np.zeros((h_canv, w_canv), dtype=np.float32)
                lowres_accum = np.zeros((h_canv, w_canv), dtype=np.float32)
                highres_accum = np.zeros((h_canv, w_canv), dtype=np.float32)
                
                cx_s, cy_s = w_canv / 2.0, h_canv / 2.0
                
                # --- CPU: Pre-calculate Global Detection Boxes ---
                canvas_boxes = [] 
                global_detection_rects = []
                if external_quality_map:
                     for r_q in range(GRID_ROWS):
                        for c_q in range(GRID_COLS):
                            c_idx_q = r_q * GRID_COLS + c_q + 1
                            t_frame_num = frame_num + CAM_OFFSETS[r_q * 5 + c_q]
                            idx = t_frame_num - 1
                            
                            if c_idx_q in external_quality_map:
                                det_data = external_quality_map[c_idx_q]
                                if 0 <= idx < len(det_data):
                                    boxes = det_data[idx]
                                    if len(boxes) > 0 and c_idx_q in final_transforms:
                                        H_mat = final_transforms[c_idx_q]
                                        for b in boxes:
                                            pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float32).reshape(-1, 1, 2)
                                            trans_pts = cv2.perspectiveTransform(pts, H_mat).reshape(-1, 2)
                                            if ENABLE_SPHERICAL_PROJECTION:
                                                dx = trans_pts[:, 0] - cx_s
                                                dy = trans_pts[:, 1] - cy_s
                                                r_planar = np.sqrt(dx*dx + dy*dy)
                                                r_planar = np.maximum(r_planar, 1e-5)
                                                theta = np.arctan(r_planar / F_PIX)
                                                r_sph = F_PIX * theta
                                                scale_factor = r_sph / r_planar
                                                trans_pts[:, 0] = cx_s + dx * scale_factor
                                                trans_pts[:, 1] = cy_s + dy * scale_factor
                                            
                                            poly = trans_pts.astype(np.int32).reshape(-1, 1, 2)
                                            if DRAW_DETECTION_BOXES:
                                                canvas_boxes.append(poly)
                                            
                                            bx, by, bw, bh = cv2.boundingRect(poly)
                                            global_detection_rects.append((bx, by, bw, bh))

                source_borders_to_draw = []

                for r in range(GRID_ROWS):
                    for c in range(GRID_COLS):
                        cam_idx = r * GRID_COLS + c + 1
                        if cam_idx not in map_storage: 
                            continue
                        if cam_idx not in images or images[cam_idx] is None:
                            continue
                        img_np = images[cam_idx]
                        target_frame_num = frame_num + CAM_OFFSETS[r * 5 + c]
                        is_low = get_lowres_flag(r, c, target_frame_num, external_quality_map)
                        
                        # Override is_low if overlap with global detections
                        if is_low and global_detection_rects:
                             res_item = map_storage[cam_idx]
                             c_bbox = res_item['bbox']
                             cx, cy, cw, ch = c_bbox
                             for (gx, gy, gw, gh) in global_detection_rects:
                                 ix = max(cx, gx)
                                 iy = max(cy, gy)
                                 iw = min(cx + cw, gx + gw) - ix
                                 ih = min(cy + ch, gy + gh) - iy
                                 if iw > 0 and ih > 0:
                                     is_low = False
                                     break

                        if ENABLE_VIGNETTING_CORR and vig_map is not None:
                            img_np = np.clip(img_np.astype(np.float32) * vig_map, 0, 255).astype(np.uint8)
                        if gain_scalars and cam_idx in gain_scalars:
                            img_np = np.clip(img_np.astype(np.float32) * float(gain_scalars[cam_idx]), 0, 255).astype(np.uint8)
                        if is_low:
                            small = cv2.resize(img_np, (RAW_WIDTH // DOWNSAMPLE_RATIO, RAW_HEIGHT // DOWNSAMPLE_RATIO), interpolation=cv2.INTER_AREA)
                            img_np = cv2.resize(small, (RAW_WIDTH, RAW_HEIGHT), interpolation=cv2.INTER_NEAREST)
                        res_item = map_storage[cam_idx]
                        x, y, w, h = res_item['bbox']
                        m1, m2 = precomputed_maps[cam_idx]
                        warped = cv2.remap(img_np, m1, m2, interpolation=cv2.INTER_NEAREST if is_low else cv2.INTER_LINEAR)
                        fusion_scale = 0.01 if is_low else 1.0
                        numerator[y:y+h, x:x+w, :] += warped.astype(np.float32) * fusion_scale
                        denominator[y:y+h, x:x+w] += res_item['weight'] * fusion_scale
                        if is_low:
                            lowres_accum[y:y+h, x:x+w] += res_item['weight']
                        else:
                            highres_accum[y:y+h, x:x+w] += res_item['weight']
                        
                        if DRAW_SOURCE_BORDERS and cam_idx in precomputed_borders:
                            source_borders_to_draw.append(precomputed_borders[cam_idx])


                den = np.clip(denominator, 1e-6, None)
                res = np.clip(numerator / den[..., None], 0, 255).astype(np.uint8)
                if ENABLE_LOWRES_TINT:
                    final_tint_mask = np.clip(lowres_accum, 0, 1.0)
                    if final_tint_mask.max() > 0.01:
                        alpha_map = np.repeat(final_tint_mask[..., None], 3, axis=2) * LOWRES_TINT_ALPHA
                        res = np.clip(res.astype(np.float32) * (1.0 - alpha_map) + np.array(LOWRES_TINT_COLOR, dtype=np.float32) * alpha_map, 0, 255).astype(np.uint8)
                
                if DRAW_SOURCE_BORDERS and source_borders_to_draw:
                    cv2.polylines(res, source_borders_to_draw, True, (200, 200, 200), 1, cv2.LINE_AA)

                if DRAW_DETECTION_BOXES and canvas_boxes:
                    for poly in canvas_boxes:
                        cv2.polylines(res, [poly], True, (0, 255, 0), 2)
            t1_frame = time.time()
            
            if res is not None:
                out.write(res)
                
                if DEBUG_VIEW:
                    # ... (debug view code)
                    pass

            if (i + 1) % 1 == 0: 
                print(f"\r[进度] {i+1}/{len(tasks)} | 总耗时: {time.time()-start_time:.1f}s | 单帧耗时: {(t1_frame-t0_frame)*1000:.1f}ms", end="")

    except KeyboardInterrupt:
        print("\n[!] 用户强制中断")
    finally:
        io_pool.shutdown()
        cv2.destroyAllWindows()
        out.release()
        print(f"\n[OK] 完成。结果已保存至 {SAVE_PATH}")

if __name__ == "__main__":
    main()
