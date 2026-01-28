import cv2
import numpy as np
import os
import sys
import importlib.util
import traceback

# 动态加载 lv2-color_obs.py
spec = importlib.util.spec_from_file_location("lv2_color_obs", "lv2-color_obs.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

def init_stitching_env():
    """
    初始化拼接环境，执行预计算，并设置 Worker 全局变量
    返回: grid_paths, camera_maps
    """
    print("[*] 初始化拼接环境...")
    # 1. 初始化路径和配置
    grid_paths = [[core.get_target_folder(os.path.join(core.ROOT_DIR, f"Camera{r}-{c}"), core.SUBFOLDER_INDEX) for c in range(1,6)] for r in range(1,6)]
    tasks, camera_maps = core.build_maps_and_get_tasks(grid_paths)
    
    if not tasks:
        print("[-] 错误：无有效任务")
        return None, None

    # 2. 预计算阶段 (参考 main 函数中的逻辑)
    print("[*] 正在进行预计算阶段...")
    calib_images = {}
    calib_ref = tasks[len(tasks)//2]
    print(f"[*] 使用帧 {calib_ref} 作为标定参考")
    
    for r in range(5):
        for c in range(5):
            idx = r*5 + c + 1
            name = camera_maps[r][c].get(calib_ref + core.CAM_OFFSETS[idx-1])
            if name:
                img = core.load_image_file(os.path.join(grid_paths[r][c], name), core.RAW_WIDTH, core.RAW_HEIGHT, core.DTYPE)
                if img is not None: calib_images[idx] = img

    # 计算单应矩阵和全局变换
    print("[*] 计算单应性矩阵...")
    homographies = {}
    for idx in range(1, 25):
        if idx % 5 != 0: # 水平
            H = core.calculate_single_homography(calib_images[idx], calib_images[idx+1])
            if H is not None: homographies[(idx, idx+1)] = H
        if idx <= 20: # 垂直
            H = core.calculate_single_homography(calib_images[idx], calib_images[idx+5])
            if H is not None: homographies[(idx, idx+5)] = H

    print("[*] 计算全局变换...")
    final_transforms, canvas_size, stitched_bboxes = core.calculate_global_transforms(homographies, calib_images, core.CENTER_IDX)
    
    # 初始化共享变量
    print("[*] 生成辅助映射表...")
    vig_map = core.generate_vignetting_gain_map(core.RAW_WIDTH, core.RAW_HEIGHT, core.VIG_K1, core.VIG_K2)
    map_storage = core.generate_map_storage(calib_images, final_transforms, stitched_bboxes, canvas_size)
    gain_scalars = core.calculate_gain_compensations(calib_images, final_transforms, stitched_bboxes, canvas_size)
    quality_map = core.load_external_quality_config(core.EXTERNAL_CONFIG_DIR)

    # 初始化 Worker 环境 (模拟多进程环境下的全局变量)
    core.init_worker(map_storage, canvas_size, quality_map, vig_map, gain_scalars, final_transforms)
    
    return grid_paths, camera_maps

def process_batch_grid(start_frame, end_frame, output_dir="debug_grid"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"[*] 创建输出目录: {output_dir}")
        
    # 1. 初始化路径
    grid_paths = [[core.get_target_folder(os.path.join(core.ROOT_DIR, f"Camera{r}-{c}"), core.SUBFOLDER_INDEX) for c in range(1,6)] for r in range(1,6)]
    tasks, camera_maps = core.build_maps_and_get_tasks(grid_paths)
    quality_map = core.load_external_quality_config(core.EXTERNAL_CONFIG_DIR)

    print(f"[*] 开始批量生成阵列预览: {start_frame} -> {end_frame}")
    total = end_frame - start_frame + 1
    
    for count, frame_num in enumerate(range(start_frame, end_frame + 1)):
        print(f"[*] [{count+1}/{total}] 正在生成第 {frame_num} 帧阵列...", end="\r")
        
        rows = []
        for r in range(5):
            cols = []
            for c in range(5):
                cam_idx = r * 5 + c + 1
                target_frame_num = frame_num + core.CAM_OFFSETS[cam_idx - 1]
                filename = camera_maps[r][c].get(target_frame_num, None)
                path = grid_paths[r][c]
                
                img = None
                if filename and path:
                    img = core.load_image_file(os.path.join(path, filename), core.RAW_WIDTH, core.RAW_HEIGHT, core.DTYPE)
                
                if img is None:
                    img = np.zeros((core.RAW_HEIGHT, core.RAW_WIDTH, 3), dtype=np.uint8)
                else:
                    # 画检测框
                    if quality_map and cam_idx in quality_map:
                        det_data = quality_map[cam_idx]
                        idx = target_frame_num - 1
                        if 0 <= idx < len(det_data):
                            for b in det_data[idx]:
                                cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
                    
                    # 标注信息：相机 ID 和 对应帧号
                    label = f"Cam {r+1}-{c+1} | Frame: {target_frame_num}"
                    cv2.putText(img, label, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 5)

                # 缩小以便合成大图
                small_img = cv2.resize(img, (core.RAW_WIDTH // 4, core.RAW_HEIGHT // 4))
                cols.append(small_img)
            rows.append(np.hstack(cols))
        
        grid_result = np.vstack(rows)
        
        # 在整张大图底部或顶部加一个总帧号标注（可选，这里加在左上角）
        cv2.putText(grid_result, f"TOTAL FRAME: {frame_num}", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 10)
        
        save_name = os.path.join(output_dir, f"grid_{frame_num}.jpg")
        cv2.imwrite(save_name, grid_result)

    print(f"\n[+] 批量处理完成，结果保存在 {output_dir}")

if __name__ == "__main__":
    # 批量生成 360 到 560 帧的阵列预览
    process_batch_grid(360, 560, "debug_grid")
