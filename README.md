# OmniStitch-GPU

OmniStitch-GPU 是一个高性能的多相机全景拼接与目标监测可视化系统。它能够实时处理大规模相机阵列（如 5x5 矩阵）的视频流，支持 GPU 加速拼接、非均匀成像模拟、曝光补偿以及智能目标关注逻辑。

## 核心特性

- **高性能拼接引擎**: 
  - 支持 **PyTorch GPU 加速** (使用 `grid_sample`)，大幅提升大尺寸画布的渲染速度。
  - 具备 **CPU 自动回退机制**：当 GPU 环境不可用时，程序可自动切换至 OpenCV CPU 模式运行。
- **智能成像系统**:
  - **非均匀成像模拟**: 支持设置特定相机的低分辨率采样模式。
  - **动态红色遮罩 (Lowres Tint)**: 自动为低分辨率区域添加半透明遮罩，突出显示重点关注区域。
  - **全局检测联动**: 只要任意相机检测到目标，所有覆盖该目标的相机画面将强制切换为高清模式（移除红色遮罩），确保目标始终清晰。
- **图像增强与校正**:
  - **球面投影 (Spherical Projection)**: 纠正大视场下的图像畸变。
  - **暗角矫正 (Vignetting Correction)**: 消除镜头边缘失光。
  - **曝光补偿 (Exposure Compensation)**: 自动平衡多相机间的亮度差异。
- **稳健性设计**:
  - **懒加载与超时检测**: 优化库导入速度，防止 GPU 初始化死锁。
  - **异步 IO**: 使用 `ThreadPoolExecutor` 并行加载图像，提高吞吐量。

## 环境要求

- Windows / Linux
- Python 3.8+
- OpenCV (opencv-python)
- PyTorch (可选，用于 GPU 加速)
- Numpy

## 快速开始

1. **配置数据路径**: 修改脚本中的 `ROOT_DIR` 和 `EXTERNAL_CONFIG_DIR` 指向您的原始数据和检测结果 (.npy)。
2. **运行脚本**:
   ```bash
   python lv2-color_obs_gpu.py
   ```
3. **参数调节**:
   - `ENABLE_LOWRES_TINT`: 开启/关闭低清遮罩。
   - `DRAW_DETECTION_BOXES`: 开启/关闭目标框显示。
   - `FRAME_RANGE`: 指定处理的帧范围。

## 项目结构

- `lv2-color_obs_gpu.py`: 核心逻辑脚本（支持 GPU/CPU 双路径）。
- `WORK_SUMMARY_2026-01-27.md`: 最近一次的重要更新说明。

## 许可证

MIT License
