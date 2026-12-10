from pathlib import Path

import cv2

project = Path(__file__).resolve().parent.parent
image_path = project / "data" / "practice" / "dock_000004_multi.jpg"
label_path = image_path.with_suffix(".txt")

image = cv2.imread(str(image_path))
if image is None:
    raise SystemExit(f"Could not open {image_path}")

height, width = image.shape[:2]

for number, row in enumerate(label_path.read_text().splitlines(), start=1):
    class_id, cx, cy, bw, bh = row.split()
    cx, cy, bw, bh = map(float, (cx, cy, bw, bh))

    left = round((cx - bw / 2) * width)
    top = round((cy - bh / 2) * height)
    right = round((cx + bw / 2) * width)
    bottom = round((cy + bh / 2) * height)

    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(image, f"Box {number}", (left, max(15, top - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

cv2.imshow("Frame 4 - saved labels", image)
cv2.waitKey(0)
cv2.destroyAllWindows()