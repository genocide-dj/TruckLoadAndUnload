from pathlib import Path

import cv2

project = Path(__file__).resolve().parent.parent
video_path = project / "data" / "raw" / "dock.mp4"

# Trial crop in original-frame pixels: left, top, right, bottom.
left, top, right, bottom = 70, 240, 300, 480

# Yellow gate endpoints in the original 480 x 854 frame.
gate_a = (127, 353)
gate_b = (171, 337)

video = cv2.VideoCapture(str(video_path))
try:
    if not video.isOpened():
        raise SystemExit(f"Could not open {video_path}")

    for frame_number in range(60):
        success, frame = video.read()
        if not success:
            break

        crop = frame[top:bottom, left:right].copy()

        # The crop has a new origin. Shift the gate into crop coordinates.
        a = (gate_a[0] - left, gate_a[1] - top)
        b = (gate_b[0] - left, gate_b[1] - top)
        cv2.line(crop, a, b, (0, 255, 255), 2)

        preview = cv2.resize(crop, None, fx=2, fy=2)
        cv2.putText(preview, f"Frame {frame_number}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Counting area - Space advances, Q quits", preview)

        if cv2.waitKey(0) & 0xFF == ord("q"):
            break
finally:
    video.release()
    cv2.destroyAllWindows()