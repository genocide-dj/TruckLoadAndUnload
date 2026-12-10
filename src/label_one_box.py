from pathlib import Path

import cv2
frame_number = 10

project = Path(__file__).resolve().parent.parent
video_path = project / "data" / "raw" / "dock.mp4"
practice_dir = project / "data" / "practice"
practice_dir.mkdir(parents=True, exist_ok=True)

video = cv2.VideoCapture(str(video_path))
try:
    if not video.isOpened():
        raise SystemExit(f"Could not open {video_path}")

    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = video.read()
    if not success:
        raise SystemExit(f"Could not read frame {frame_number}.")
finally:
    video.release()

# Drag a rectangle around the moving carton, then press Enter.
x, y, width, height = cv2.selectROI(
    "Select the carton on the rollers", frame, showCrosshair=True
)
cv2.destroyAllWindows()

if width == 0 or height == 0:
    raise SystemExit("Selection cancelled. Run the script again to retry.")

# YOLO labels use the center and size as fractions of the whole image.
image_height, image_width = frame.shape[:2]
center_x = (x + width / 2) / image_width
center_y = (y + height / 2) / image_height
box_width = width / image_width
box_height = height / image_height

# For this project, class 0 means box.
label = f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"

image_path = practice_dir / f"dock_{frame_number:06d}.jpg"
label_path = practice_dir / f"dock_{frame_number:06d}.txt"

if not cv2.imwrite(str(image_path), frame):
    raise SystemExit(f"Could not save {image_path}")

label_path.write_text(label + "\n", encoding="utf-8")
print(f"Saved frame: {image_path}")
print(f"Saved label: {label}")