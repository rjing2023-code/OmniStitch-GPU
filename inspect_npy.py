import numpy as np
import os

npy_path = r'E:\data\12-29_avi\npy\Camera3-3.npy'
if os.path.exists(npy_path):
    data = np.load(npy_path, allow_pickle=True)
    print(f"File: {os.path.basename(npy_path)}")
    print(f"Shape: {data.shape}")
    print(f"Total frames (len): {len(data)}")
    
    # Find a frame with detections
    found = False
    for i, frame_data in enumerate(data):
        if len(frame_data) > 0:
            print(f"\nFound detections at frame {i}:")
            print(f"Detections count: {len(frame_data)}")
            print(f"First detection: {frame_data[0]}")
            print(f"Shape of first detection: {np.array(frame_data[0]).shape}")
            found = True
            break
    if not found:
        print("\nNo frames with detections found in this file.")
else:
    print(f"File not found: {npy_path}")
