"""
Tool for creating a video out of a series of images.
"""

import cv2
import numpy as np
from PIL import Image


def images_to_video(images, output_path="output.avi", fps=30):
    """
    Convert a list of PIL Images to an uncompressed AVI video.
    """
    if not images:
        raise ValueError("The images list is empty")

    # Convert first image to array to get dimensions
    first_frame = cv2.cvtColor(np.array(images[0]), cv2.COLOR_RGB2BGR)
    height, width = first_frame.shape[:2]

    # FourCC for uncompressed AVI (raw frames)
    fourcc = cv2.VideoWriter_fourcc(*"I420")  # raw YUV420p, widely supported
    # Alternative: 'DIB ' (RGB raw, very large files but truly uncompressed)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img in images:
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        out.write(frame)

    out.release()
    print(f"Uncompressed video saved to {output_path}")
