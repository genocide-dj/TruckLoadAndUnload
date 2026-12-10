from pathlib import Path

import cv2

project = Path(__file__).resolve().parent.parent
video_path = project / "data" / "raw" / "dock.mp4"
image_path = project / "outputs" / "first_frame.jpg"

video = cv2.VideoCapture(str(video_path))
try:
    if not video.isOpened():
        raise SystemExit(f"Could not open {video_path}")

    success, frame = video.read()
    if not success:
        raise SystemExit("The video opened, but the first frame could not be read.")

    fps = video.get(cv2.CAP_PROP_FPS)
finally:
    video.release()

height, width = frame.shape[:2]
print(f"Frame size: {width} x {height} pixels")
print(f"Source frame rate: {fps:.2f} FPS")

if not cv2.imwrite(str(image_path), frame):
    raise SystemExit(f"Could not save {image_path}")

print(f"Saved {image_path}")