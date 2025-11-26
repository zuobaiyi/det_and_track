#!/usr/bin/env python
import cv2
import os
import glob

# Configuration
vis_dir = './results/v2v4real/fusion_test_vis/evaluation_multi_sensor_differentiable_kalman_filter_Car_val_0000_H1_epoch_0/visualization'
output_video = './results/v2v4real/fusion_test_vis/seq_0000_fusion_tracking.mp4'
fps = 10

# Get all PNG files sorted by name
image_files = sorted(glob.glob(os.path.join(vis_dir, 'seq_0000_frame_*.png')))
print(f"Found {len(image_files)} frames")

if len(image_files) == 0:
    print("No images found!")
    exit(1)

# Read first frame to get dimensions
first_frame = cv2.imread(image_files[0])
height, width, _ = first_frame.shape
print(f"Video dimensions: {width}x{height}")

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Write all frames
for i, img_path in enumerate(image_files):
    frame = cv2.imread(img_path)
    video_writer.write(frame)
    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/{len(image_files)} frames")

video_writer.release()
print(f"Video saved to: {output_video}")
