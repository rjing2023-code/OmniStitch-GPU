import numpy as np
import os

config_dir = r'E:\data\12-29_avi\npy'
for r in range(1, 6):
    for c in range(1, 6):
        filename = f"Camera{r}-{c}.npy"
        file_path = os.path.join(config_dir, filename)
        if os.path.exists(file_path):
            data = np.load(file_path, allow_pickle=True)
            for frame_idx, boxes in enumerate(data):
                if len(boxes) > 0:
                    print(f"{filename} Frame {frame_idx+1}: {boxes[0]}")
                    # Check if boxes have more than 5 elements (x1, y1, x2, y2, score, [id])
                    if len(boxes[0]) > 5:
                        print(f"Found ID: {boxes[0][5]}")
                    break
            break
    break
