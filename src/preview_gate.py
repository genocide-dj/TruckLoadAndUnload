from pathlib import Path

import cv2

project = Path(__file__).resolve().parent.parent
video_path = project / "data" / "raw" / "dock.mp4"

# Original 480 x 854 frame. Each point is (x, y), measured from the top left.
point_a = (167, 447)
point_b = (245, 401)

video = cv2.VideoCapture(str(video_path))
try:
    if not video.isOpened():
        raise SystemExit(f"Could not open {video_path}")

    while True:
        if video.get(cv2.CAP_PROP_POS_FRAMES) >= 60:
            break
        success, frame = video.read()
        if not success:
            break

        cv2.line(frame, point_a, point_b, (0, 255, 0), 3)
        cv2.line(frame, (127, 353), (171, 337), (0, 255, 255), 2)
        cv2.circle(frame, point_a, 5, (0, 255, 255), -1)
        cv2.circle(frame, point_b, 5, (0, 255, 255), -1)

        frame_number = int(video.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        cv2.putText(
            frame, f"Frame {frame_number}", (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )

        cv2.imshow("Dock gate - press a key to advance, Q to quit", frame)
        if cv2.waitKey(0) & 0xFF == ord("q"):
            break
finally:
    video.release()
    cv2.destroyAllWindows()