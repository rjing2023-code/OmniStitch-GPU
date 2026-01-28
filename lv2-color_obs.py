import cv2
import numpy as np
import os
import time
import re
import gc
from multiprocessing import Pool, cpu_count
from functools import partial
from collections import deque

# ================= 配置区 =================
DEBUG_VIEW = False           # 开启/关闭弹窗检查
DEBUG_DISPLAY_HEIGHT = 800  # 弹窗显示的高度（像素），宽度会自动等比缩放




ROOT_DIR = 'E:\\data\\12-29'
SAVE_PATH = 'result3.mp4' 
FPS = 20
FRAME_SKIP = 1
FRAME_RANGE = (1, 690)  

SUBFOLDER_INDEX = 0  

# --- [低清区域染色配置] ---
ENABLE_LOWRES_TINT = True        
LOWRES_TINT_COLOR = (0, 0, 255)  
LOWRES_TINT_ALPHA = 0.15          

# --- [外部清晰度/检测控制] ---
ENABLE_EXTERNAL_QUALITY_CONFIG = True   
EXTERNAL_CONFIG_DIR = 'E:\\data\\12-29_avi\\npy' 
DRAW_DETECTION_BOXES = True             

# --- [现有功能开关] ---
ENABLE_SPHERICAL_PROJECTION = True     
DRAW_SOURCE_BORDERS = False 

# --- [非均匀成像] ---
NON_UNIFORM_VIEW = True              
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
CORES = max(1, min(cpu_count() - 2, 4)) 

# ==============================================================================
# 共享内存变量
# ==============================================================================
SHARED_MAP_STORAGE = None
SHARED_CANVAS_SIZE = None
SHARED_QUALITY_MAP = None 
SHARED_VIG_MAP = None 
SHARED_GAIN_SCALARS = None 
SHARED_TRANSFORMS = None  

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

def get_lowres_flag(r, c, frame_num):
    cam_idx = r * 5 + c + 1
    if ENABLE_EXTERNAL_QUALITY_CONFIG and SHARED_QUALITY_MAP is not None:
        if cam_idx in SHARED_QUALITY_MAP:
            det_data = SHARED_QUALITY_MAP[cam_idx]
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

def load_image_file(path, width, height, dtype):
    if not path or not os.path.exists(path): return None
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
# 暗角与增益处理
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
    # 预先应用 1/2.2 指数，将暗角补偿从 (I^2.2 * V)^(1/2.2) 简化为 I * V^(1/2.2)
    gain_map_corrected = np.power(gain_map, 1.0 / 2.2)
    return np.dstack([gain_map_corrected] * 3).astype(np.float32)

def apply_vignetting_correction(img_u8):
    if SHARED_VIG_MAP is None: return img_u8
    # 简化后的计算：直接在 sRGB 空间进行近似线性的乘法，大幅提升速度
    return np.clip(img_u8.astype(np.float32) * SHARED_VIG_MAP, 0, 255).astype(np.uint8)

# ==============================================================================
# Worker: 核心修复点 (坐标映射同步)
# ==============================================================================
def init_worker(map_storage, canvas_size, quality_map, vig_map, gain_scalars, transforms):
    global SHARED_MAP_STORAGE, SHARED_CANVAS_SIZE, SHARED_QUALITY_MAP, SHARED_VIG_MAP, SHARED_GAIN_SCALARS, SHARED_TRANSFORMS
    SHARED_MAP_STORAGE = map_storage
    SHARED_CANVAS_SIZE = canvas_size
    SHARED_QUALITY_MAP = quality_map 
    SHARED_VIG_MAP = vig_map 
    SHARED_GAIN_SCALARS = gain_scalars 
    SHARED_TRANSFORMS = transforms
    gc.collect()

def process_single_frame_stitching(ref_frame_num, grid_paths, camera_maps):
    global SHARED_MAP_STORAGE, SHARED_CANVAS_SIZE, SHARED_GAIN_SCALARS, SHARED_TRANSFORMS, SHARED_QUALITY_MAP
    
    w_canv, h_canv = SHARED_CANVAS_SIZE
    numerator = np.zeros((h_canv, w_canv, 3), dtype=np.float32)
    denominator = np.zeros((h_canv, w_canv, 1), dtype=np.float32)
    lowres_accum = np.zeros((h_canv, w_canv), dtype=np.float32)
    highres_accum = np.zeros((h_canv, w_canv), dtype=np.float32)
    
    canvas_boxes = []
    cx_s, cy_s = w_canv / 2.0, h_canv / 2.0

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cam_idx = r * GRID_COLS + c + 1
            if cam_idx not in SHARED_MAP_STORAGE: continue
            
            target_frame_num = ref_frame_num + CAM_OFFSETS[r * 5 + c]
            is_low = get_lowres_flag(r, c, target_frame_num)
            
            filename = camera_maps[r][c].get(target_frame_num, None)
            path = grid_paths[r][c]
            
            if filename and path:
                img = load_image_file(os.path.join(path, filename), RAW_WIDTH, RAW_HEIGHT, DTYPE)
                if img is not None:
                    # 基础处理 (暗角、增益、低清)
                    if ENABLE_VIGNETTING_CORR: img = apply_vignetting_correction(img)
                    if SHARED_GAIN_SCALARS and cam_idx in SHARED_GAIN_SCALARS:
                        img = np.clip(img.astype(np.float32) * SHARED_GAIN_SCALARS[cam_idx], 0, 255).astype(np.uint8)
                    if is_low:
                        small = cv2.resize(img, (RAW_WIDTH // DOWNSAMPLE_RATIO, RAW_HEIGHT // DOWNSAMPLE_RATIO))
                        img = cv2.resize(small, (RAW_WIDTH, RAW_HEIGHT), interpolation=cv2.INTER_NEAREST)
                    
                    # 图像重采样
                    storage_item = SHARED_MAP_STORAGE[cam_idx]
                    x, y, wr, hr = storage_item['bbox']
                    interp_mode = cv2.INTER_NEAREST if is_low else cv2.INTER_LINEAR
                    warped_img = cv2.remap(img, storage_item['map_x'], storage_item['map_y'], interp_mode)
                    
                    # 使用预计算的权重
                    weight = storage_item['weight']
                    
                    if is_low: lowres_accum[y:y+hr, x:x+wr] += weight
                    else: highres_accum[y:y+hr, x:x+wr] += weight

                    fusion_scale = 0.01 if is_low else 1.0
                    numerator[y:y+hr, x:x+wr] += warped_img.astype(np.float32) * fusion_scale
                    denominator[y:y+hr, x:x+wr] += np.expand_dims(weight * fusion_scale, -1)
                    
                    # --- [重点修复：画框映射逻辑] ---
                    if DRAW_DETECTION_BOXES and SHARED_QUALITY_MAP and cam_idx in SHARED_QUALITY_MAP:
                        det_data = SHARED_QUALITY_MAP[cam_idx]
                        # npy 数据从第 1 帧开始存(data[0]是Frame 1)，所以索引需减 1
                        idx = target_frame_num - 1
                        if 0 <= idx < len(det_data):
                            boxes = det_data[idx]
                            if len(boxes) > 0 and cam_idx in SHARED_TRANSFORMS:
                                H = SHARED_TRANSFORMS[cam_idx]
                                for b in boxes:
                                    # 1. 将原始框(x1,y1,x2,y2)转为平铺画布坐标
                                    pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], dtype=np.float32).reshape(-1, 1, 2)
                                    trans_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
                                    
                                    # 2. 球面投影映射
                                    if ENABLE_SPHERICAL_PROJECTION:
                                        # 计算相对于投影中心的偏移
                                        dx = trans_pts[:, 0] - cx_s
                                        dy = trans_pts[:, 1] - cy_s
                                        r_planar = np.sqrt(dx*dx + dy*dy)
                                        r_planar = np.maximum(r_planar, 1e-5)
                                        
                                        # 核心映射公式：
                                        # 图像生成时是: r_planar = F * tan(theta)
                                        # 所以框转换是: theta = atan(r_planar / F)
                                        # 球面坐标 r_sph = F * theta
                                        theta = np.arctan(r_planar / F_PIX)
                                        r_sph = F_PIX * theta
                                        
                                        # 计算缩放因子并应用
                                        scale_factor = r_sph / r_planar
                                        trans_pts[:, 0] = cx_s + dx * scale_factor
                                        trans_pts[:, 1] = cy_s + dy * scale_factor
                                    
                                    canvas_boxes.append(trans_pts.astype(np.int32).reshape(-1, 1, 2))

    final_canvas = np.clip(numerator / np.maximum(denominator, 1e-6), 0, 255).astype(np.uint8)
    
    # 低清染色
    if ENABLE_LOWRES_TINT:
        final_tint_mask = np.clip(np.clip(lowres_accum, 0, 1.0) - np.clip(highres_accum, 0, 1.0), 0, 1.0)
        if np.any(final_tint_mask > 0.01):
            alpha_map = np.dstack([final_tint_mask] * 3) * LOWRES_TINT_ALPHA
            blended = final_canvas.astype(np.float32) * (1.0 - alpha_map) + np.full_like(final_canvas, LOWRES_TINT_COLOR, dtype=np.float32) * alpha_map
            final_canvas = np.clip(blended, 0, 255).astype(np.uint8)

    # 绘制检测框
    if DRAW_DETECTION_BOXES:
        for poly in canvas_boxes:
            cv2.polylines(final_canvas, [poly], True, (0, 255, 0), 2)

    return final_canvas

# ==============================================================================
# 拼接算法逻辑 (完全保留原始版本)
# ==============================================================================

def calculate_gain_compensations(images, final_transforms, stitched_bboxes, canvas_size):
    if not ENABLE_EXPOSURE_COMPENSATION: return {i: 1.0 for i in images.keys()}
    gains = {CENTER_IDX: 1.0}; queue = deque([CENTER_IDX]); visited = {CENTER_IDX}
    warped_cache = {}
    def get_warped_gray(idx):
        if idx in warped_cache: return warped_cache[idx]
        img = images[idx]
        if ENABLE_VIGNETTING_CORR: img = apply_vignetting_correction(img)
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

def detect_uniform_keypoints(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    cell_h, cell_w = (H + 7) // 8, (W + 7) // 8
    orb = cv2.ORB_create(nfeatures=ORB_N_FEATURES, fastThreshold=BASE_FAST_THRESHOLD)
    kp_lists = []
    for r in range(8):
        for c in range(8):
            mask = np.zeros_like(gray)
            mask[r*cell_h : (r+1)*cell_h, c*cell_w : (c+1)*cell_w] = 255
            kps = orb.detect(gray, mask)
            if kps: kp_lists.extend(sorted(kps, key=lambda x: x.response, reverse=True)[:MAX_KEYPOINTS_PER_CELL])
    return orb.compute(gray, kp_lists)

def calculate_single_homography(img_template, img_source):
    """
    使用 SIFT + 降采样 + MAGSAC 计算 Source 到 Template 的单应性矩阵 H
    """
    # 1. 降采样设置 (参考参考算法，提升速度)
    scale = 1
    h, w = img_template.shape[:2]
    
    small_size = (w // scale, h // scale)
    
    # img_template 是目标(dst), img_source 是待变换图(src)
    tmpl_small = cv2.resize(img_template, small_size, interpolation=cv2.INTER_LINEAR)
    src_small = cv2.resize(img_source, small_size, interpolation=cv2.INTER_LINEAR)

    # 2. SIFT 特征提取
    # nfeatures=2000, contrastThreshold=0.03 等参数来自参考算法
    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.03, edgeThreshold=15)
    
    kp_tmpl, des_tmpl = sift.detectAndCompute(tmpl_small, None)
    kp_src, des_src = sift.detectAndCompute(src_small, None)

    # 基础检查
    if des_tmpl is None or des_src is None or len(kp_tmpl) < 10 or len(kp_src) < 10:
        return None

    # 3. 特征匹配 (KNN + Ratio Test)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    # Query=Template, Train=Source (为了保持和原代码一致的左图右图显示习惯)
    matches = bf.knnMatch(des_tmpl, des_src, k=2) 
    
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance: # Lowe's ratio test
            good_matches.append(m)
            
    # 参考算法中的最小匹配数阈值
    if len(good_matches) < 8: 
        return None

    # 4. 提取坐标点
    # 注意：findHomography 需要 src_pts(待变换图) 和 dst_pts(目标图)
    # 我们的匹配关系是：Query(Template) -> Train(Source)
    # 所以 src_pts 来自 trainIdx, dst_pts 来自 queryIdx
    src_pts = np.float32([kp_src[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_tmpl[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 5. 计算单应性矩阵 (优先使用 USAC_MAGSAC)
    H_small = None
    mask = None
    try:
        # OpenCV 4.5+ 推荐使用 USAC_MAGSAC，更稳健
        H_small, mask = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 1.0, maxIters=3000)
    except AttributeError:
        # 旧版本 fallback 到 LMEDS 或 RANSAC
        H_small, mask = cv2.findHomography(src_pts, dst_pts, cv2.LMEDS)

    if H_small is None:
        return None

    # 6. Refinement (参考算法中的优化步骤：仅用内点重算 H)
    final_inliers_count = 0
    if mask is not None:
        inliers_mask = mask.ravel() == 1
        final_inliers_count = np.sum(inliers_mask)
        
        # 只要内点数量达标 (参考算法用8，这里兼容你的 MIN_INLIER_COUNT)
        threshold = max(8, globals().get('MIN_INLIER_COUNT', 10))
        
        if final_inliers_count > threshold:
            src_inliers = src_pts[inliers_mask]
            dst_inliers = dst_pts[inliers_mask]
            # method=0 使用所有内点进行最小二乘拟合
            H_refined, _ = cv2.findHomography(src_inliers, dst_inliers, method=0)
            if H_refined is not None:
                H_small = H_refined
        else:
            return None # 内点不够，视为失败
    else:
        return None

    # 7. 将 H 从小图坐标系还原到原图坐标系
    # H_original = Scale_Matrix * H_small * Scale_Matrix_Inv
    H = H_small.copy()
    H[0, 2] *= scale  # 平移 x
    H[1, 2] *= scale  # 平移 y
    H[2, 0] /= scale  # 透视 x
    H[2, 1] /= scale  # 透视 y
    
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
    # 为保证球面投影中心在画布中心，需将 bounds 对齐到参考相机中心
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
        m1, m2 = cv2.convertMaps(m_x, m_y, cv2.CV_16SC2)
        
        # 预计算权重掩码以加速 process_single_frame_stitching
        mask_src = np.full((RAW_HEIGHT, RAW_WIDTH), 255, dtype=np.uint8)
        warped_mask = cv2.remap(mask_src, m1, m2, cv2.INTER_LINEAR)
        weight = warped_mask.astype(np.float32) / 255.0
        weight[weight < 0.05] = 0
        
        map_storage[i] = {'bbox': bbox, 'map_x': m1, 'map_y': m2, 'weight': weight}
    return map_storage

def build_maps_and_get_tasks(grid_paths):
    camera_maps = [[{} for _ in range(5)] for _ in range(5)]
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

def main():
    print(f"[*] 初始化...")
    start_time = time.time()
    
    # 加载外部配置
    external_quality_map = load_external_quality_config(EXTERNAL_CONFIG_DIR) if ENABLE_EXTERNAL_QUALITY_CONFIG else None
    
    # 构建路径和任务
    grid_paths = [[get_target_folder(os.path.join(ROOT_DIR, f"Camera{r}-{c}"), SUBFOLDER_INDEX) for c in range(1,6)] for r in range(1,6)]
    tasks, camera_maps = build_maps_and_get_tasks(grid_paths)
    
    if not tasks: 
        return print("[-] 无有效任务")
    
    # ------------------- 预计算阶段 (标定与映射) -------------------
    print("[*] 正在计算标定参数...")
    
    # 加载中间帧作为标定参考
    calib_images = {}
    calib_ref = tasks[len(tasks)//2]
    for r in range(5):
        for c in range(5):
            idx = r*5+c+1
            name = camera_maps[r][c].get(calib_ref + CAM_OFFSETS[idx-1])
            if name: 
                calib_images[idx] = load_image_file(os.path.join(grid_paths[r][c], name), RAW_WIDTH, RAW_HEIGHT, DTYPE)

    # 计算单应性矩阵
    homographies = {}
    for r in range(5):
        for c in range(5):
            idx = r*5+c+1
            if c < 4: # 右侧邻居
                H = calculate_single_homography(calib_images[idx], calib_images[idx+1])
                if H is not None: homographies[(idx, idx+1)] = H
            if r < 4: # 下方邻居
                H = calculate_single_homography(calib_images[idx], calib_images[idx+5])
                if H is not None: homographies[(idx, idx+5)] = H

    # 全局坐标变换
    final_transforms, canvas_size, stitched_bboxes = calculate_global_transforms(homographies, calib_images, CENTER_IDX)
    
    # 生成映射表
    print("[*] 生成映射表...")
    map_storage = generate_map_storage(calib_images, final_transforms, stitched_bboxes, canvas_size)
    
    # 生成辅助Map (暗角/增益)
    vig_map = generate_vignetting_gain_map(RAW_WIDTH, RAW_HEIGHT, VIG_K1, VIG_K2) if ENABLE_VIGNETTING_CORR else None
    gain_scalars = calculate_gain_compensations(calib_images, final_transforms, stitched_bboxes, canvas_size)
    
    # ------------------- 处理循环 -------------------
    print(f"[*] 开始处理 {len(tasks)} 帧 | 画布尺寸: {canvas_size}")
    
    out = cv2.VideoWriter(SAVE_PATH, cv2.VideoWriter_fourcc(*'mp4v'), FPS, canvas_size)
    worker_func = partial(process_single_frame_stitching, grid_paths=grid_paths, camera_maps=camera_maps)
    
    try:
        # !!! 重要 !!! 
        # 如果开启 DEBUG_VIEW，强制使用单进程 (process_count=1)
        # 否则多进程下 cv2.imshow 无法响应按键，甚至会死锁
        process_count = 1 if DEBUG_VIEW else CORES
        print(f"[*] 运行模式: {'调试 (单核)' if DEBUG_VIEW else f'并行 ({process_count}核)'}")

        with Pool(process_count, init_worker, (map_storage, canvas_size, external_quality_map, vig_map, gain_scalars, final_transforms)) as pool:
            # 使用 imap 保证顺序
            for i, res in enumerate(pool.imap(worker_func, tasks, chunksize=1)):
                if res is not None:
                    # 1. 写入原始高清视频
                    out.write(res)
                    
                    # 2. 调试弹窗逻辑
                    if DEBUG_VIEW:
                        h, w = res.shape[:2]
                        # 计算缩放比例
                        scale = DEBUG_DISPLAY_HEIGHT / h
                        new_w = int(w * scale)
                        new_h = int(h * scale)
                        
                        # 缩放用于显示
                        preview_img = cv2.resize(res, (new_w, new_h))
                        
                        # 在左上角打印当前帧号方便对照
                        info_text = f"Frame: {tasks[i]} | Press SPACE to next, ESC to quit"
                        cv2.putText(preview_img, info_text, (20, 40), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        
                        cv2.imshow("Inspection (Resized)", preview_img)
                        
                        # 等待按键
                        key = cv2.waitKey(0)
                        if key == 27: # ESC 键
                            print("\n[!] 用户终止程序")
                            break
                            
                if i % 5 == 0: 
                    print(f"\r[进度] {i+1}/{len(tasks)} | 耗时: {time.time()-start_time:.1f}s", end="")

    except KeyboardInterrupt:
        print("\n[!] 用户强制中断")
    finally:
        cv2.destroyAllWindows()
        out.release()
        print(f"\n[OK] 完成。结果已保存至 {SAVE_PATH}")

if __name__ == "__main__":
    main()