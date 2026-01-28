import cv2
import numpy as np
import os
import re
from collections import deque

# ================= 配置区 (与 lv2-color_obs.py 保持一致) =================
ROOT_DIR = 'E:\\data\\12-29'
EXTERNAL_CONFIG_DIR = 'E:\\data\\12-29_avi\\npy'
RAW_WIDTH = 1440
RAW_HEIGHT = 1080
DTYPE = np.uint8
GRID_ROWS = 5
GRID_COLS = 5
CENTER_IDX = (GRID_ROWS // 2) * GRID_COLS + (GRID_COLS // 2) + 1
SUBFOLDER_INDEX = 0

# --- [相机偏移 (如果有)] ---
CAM_OFFSETS = [0] * 25 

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

def calculate_single_homography(img_template, img_source):
    if img_template is None or img_source is None: return None
    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(img_template, None)
    kp2, des2 = orb.detectAndCompute(img_source, None)
    if des1 is None or des2 is None: return None
    
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    if len(matches) < 10: return None
    
    src_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return H

def calculate_global_transforms(homographies, images, center_idx):
    final_transforms = {center_idx: np.eye(3, dtype=np.float32)}
    visited = {center_idx}
    queue = deque([center_idx])
    
    adj = {}
    for (u, v), h in homographies.items():
        adj.setdefault(u, []).append((v, h))
        adj.setdefault(v, []).append((u, np.linalg.inv(h)))
        
    while queue:
        u = queue.popleft()
        for v, h_uv in adj.get(u, []):
            if v not in visited:
                final_transforms[v] = final_transforms[u] @ h_uv
                visited.add(v)
                queue.append(v)
                
    # 计算画布大小
    min_x, min_y = float('inf'), float('inf')
    max_x, max_y = float('-inf'), float('-inf')
    stitched_bboxes = {}
    
    for idx, H in final_transforms.items():
        h, w = RAW_HEIGHT, RAW_WIDTH
        pts = np.array([[0,0], [w,0], [w,h], [0,h]], dtype=np.float32).reshape(-1, 1, 2)
        trans_pts = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        
        x_coords, y_coords = trans_pts[:, 0], trans_pts[:, 1]
        x1, y1 = np.floor(np.min(x_coords)), np.floor(np.min(y_coords))
        x2, y2 = np.ceil(np.max(x_coords)), np.ceil(np.max(y_coords))
        
        stitched_bboxes[idx] = (int(x1), int(y1), int(x2-x1), int(y2-y1))
        min_x, min_y = min(min_x, x1), min(min_y, y1)
        max_x, max_y = max(max_x, x2), max(max_y, y2)
        
    offset_H = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float32)
    for idx in final_transforms:
        final_transforms[idx] = offset_H @ final_transforms[idx]
        x, y, w, h = stitched_bboxes[idx]
        stitched_bboxes[idx] = (int(x - min_x), int(y - min_y), w, h)
        
    canvas_size = (int(max_x - min_x), int(max_y - min_y))
    return final_transforms, canvas_size, stitched_bboxes

def load_external_quality_config(config_dir):
    quality_map = {}
    for r in range(1, 6):
        for c in range(1, 6):
            cam_idx = (r-1) * 5 + (c-1) + 1
            filename = f"Camera{r}-{c}.npy"
            file_path = os.path.join(config_dir, filename)
            if os.path.exists(file_path):
                data = np.load(file_path, allow_pickle=True)
                quality_map[cam_idx] = data
    return quality_map

def get_target_folder(cam_folder, index):
    if not os.path.exists(cam_folder): return None
    if index == 0: return cam_folder
    subs = sorted([d for d in os.listdir(cam_folder) if os.path.isdir(os.path.join(cam_folder, d))])
    actual_idx = index - 1
    if 0 <= actual_idx < len(subs): return os.path.join(cam_folder, subs[actual_idx])
    return None

def main():
    print("--- 车辆框提取工具 ---")
    
    # 1. 加载数据
    quality_map = load_external_quality_config(EXTERNAL_CONFIG_DIR)
    if not quality_map:
        print("[-] 未找到 .npy 配置文件")
        return

    grid_paths = [[get_target_folder(os.path.join(ROOT_DIR, f"Camera{r}-{c}"), SUBFOLDER_INDEX) for c in range(1,6)] for r in range(1,6)]
    
    # 2. 计算标定
    print("[*] 正在计算标定参数 (使用中间帧)...")
    calib_images = {}
    # 随便找一个有图片的帧
    cam_files = {}
    for r in range(5):
        for c in range(5):
            idx = r*5+c+1
            path = grid_paths[r][c]
            if path:
                files = [f for f in os.listdir(path) if f.lower().endswith(('.raw', '.bmp'))]
                if files:
                    cam_files[idx] = {extract_frame_number(f): f for f in files}
    
    if not cam_files:
        print("[-] 未找到图像文件")
        return

    ref_frame = sorted(cam_files[CENTER_IDX].keys())[len(cam_files[CENTER_IDX]) // 2]
    for idx, files_dict in cam_files.items():
        r, c = divmod(idx-1, 5)
        name = files_dict.get(ref_frame + CAM_OFFSETS[idx-1])
        if name:
            calib_images[idx] = load_image_file(os.path.join(grid_paths[r][c], name), RAW_WIDTH, RAW_HEIGHT, DTYPE)

    homographies = {}
    for r in range(5):
        for c in range(5):
            idx = r*5+c+1
            if c < 4:
                H = calculate_single_homography(calib_images.get(idx), calib_images.get(idx+1))
                if H is not None: homographies[(idx, idx+1)] = H
            if r < 4:
                H = calculate_single_homography(calib_images.get(idx), calib_images.get(idx+5))
                if H is not None: homographies[(idx, idx+5)] = H

    final_transforms, canvas_size, _ = calculate_global_transforms(homographies, calib_images, CENTER_IDX)
    print(f"[*] 标定完成。画布尺寸: {canvas_size}")

    # 3. 交互输入
    try:
        start_frame = int(input("请输入起始帧号: "))
        end_frame = int(input("请输入结束帧号: "))
        cam_str = input("请输入初始相机 (如 1-1): ")
        r_init, c_init = map(int, cam_str.split('-'))
        init_cam_idx = (r_init-1) * 5 + (c_init-1) + 1
        
        # 显示该帧该相机的框
        idx_in_npy = start_frame - 1
        if init_cam_idx not in quality_map or idx_in_npy >= len(quality_map[init_cam_idx]):
            print("[-] 无效的起始帧或相机")
            return
            
        boxes = quality_map[init_cam_idx][idx_in_npy]
        if len(boxes) == 0:
            print("[-] 该帧该相机没有框")
            return
            
        print(f"找到 {len(boxes)} 个框:")
        for i, b in enumerate(boxes):
            print(f"  [{i}]: {b}")
            
        box_idx = int(input("请选择车辆框索引: "))
        target_box = boxes[box_idx]
    except Exception as e:
        print(f"[-] 输入错误: {e}")
        return

    # 4. 追踪逻辑
    print(f"[*] 开始从第 {start_frame} 帧追踪到第 {end_frame} 帧...")
    
    extracted_data = {idx: [ [] for _ in range(len(quality_map[idx])) ] for idx in quality_map}
    
    # 初始位置
    current_global_center = None
    
    def get_global_center(box, H):
        pts = np.array([[(box[0]+box[2])/2, (box[1]+box[3])/2]], dtype=np.float32).reshape(-1, 1, 2)
        trans_pt = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        return trans_pt[0]

    current_global_center = get_global_center(target_box, final_transforms[init_cam_idx])
    
    dist_threshold = 100 # 像素距离阈值，可根据需要调整
    
    for f in range(start_frame, end_frame + 1):
        idx_in_npy = f - 1
        found_boxes_this_frame = []
        
        centers_this_frame = []
        
        for cam_idx, cam_data in quality_map.items():
            if idx_in_npy >= len(cam_data): continue
            if cam_idx not in final_transforms: 
                print(f"  警告: 相机 {cam_idx} 未标定，跳过")
                continue
            
            H = final_transforms[cam_idx]
            boxes = cam_data[idx_in_npy]
            
            for b in boxes:
                center = get_global_center(b, H)
                dist = np.linalg.norm(center - current_global_center)
                
                if dist < dist_threshold:
                    extracted_data[cam_idx][idx_in_npy].append(b)
                    centers_this_frame.append(center)
                    found_boxes_this_frame.append((cam_idx, b))
        
        if centers_this_frame:
            # 更新中心点为当前帧所有匹配框的平均位置
            current_global_center = np.mean(centers_this_frame, axis=0)
            if f % 10 == 0:
                print(f"  Frame {f}: 找到 {len(found_boxes_this_frame)} 个匹配框")
        else:
            print(f"  Frame {f}: 未找到匹配框")
            cmd = input("  未找到匹配框。输入 's' 跳过此帧并保持位置，输入 'r' 重新手动选择，其他键停止追踪: ")
            if cmd.lower() == 's':
                continue
            elif cmd.lower() == 'r':
                try:
                    cam_str = input("    请输入当前帧的相机 (如 1-1): ")
                    r_new, c_new = map(int, cam_str.split('-'))
                    new_cam_idx = (r_new-1) * 5 + (c_new-1) + 1
                    boxes = quality_map[new_cam_idx][idx_in_npy]
                    for i, b in enumerate(boxes):
                        print(f"      [{i}]: {b}")
                    new_box_idx = int(input("    请选择框索引: "))
                    target_box = boxes[new_box_idx]
                    current_global_center = get_global_center(target_box, final_transforms[new_cam_idx])
                    extracted_data[new_cam_idx][idx_in_npy].append(target_box)
                except:
                    print("    输入无效，停止追踪")
                    break
            else:
                break

    # 5. 保存结果
    output_dir = 'extracted_npy'
    os.makedirs(output_dir, exist_ok=True)
    for cam_idx, data in extracted_data.items():
        r = (cam_idx-1) // 5 + 1
        c = (cam_idx-1) % 5 + 1
        filename = f"Camera{r}-{c}.npy"
        # 转换为 numpy array 并保持原始 list of lists 结构（如果有必要）
        # 原始格式通常是 np.array(object=list_of_frames, dtype=object)
        save_data = np.array(data, dtype=object)
        np.save(os.path.join(output_dir, filename), save_data)
        
    print(f"[*] 任务完成！结果保存在 {output_dir} 目录下。")

if __name__ == "__main__":
    main()
