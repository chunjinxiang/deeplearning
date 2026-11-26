"""Manual shot annotation tool: step through practice videos and record each attempt's start/end frames and made/missed label."""
# -----------------------------------------
# Real Basketball Shot Annotation
# -----------------------------------------

from pathlib import Path
import cv2
import pandas as pd

# Use the folder containing this script as the project root.
project_root = Path(__file__).resolve().parent

video_names = [
    "practice_session_01_camera_a_first_330s.mov"
]

# Both the original recording and this clip belong to the same session.
annotation_session_id = "practice_session_01"

# Keep new evaluation labels separate from the development labels.
output_csv = (
    project_root / "data" / "independent_test"
    / "shot_ground_truth.csv"
)
output_csv.parent.mkdir(parents=True, exist_ok=True)

columns = [
    "shot_id", "session_id", "video_id",
    "start_frame", "end_frame",
    "outcome", "label_source"
]

if output_csv.exists():
    records = pd.read_csv(output_csv).to_dict("records")
else:
    records = []

def save_records():
    pd.DataFrame(records, columns=columns).to_csv(
        output_csv, index=False
    )

stop_all = False

for video_name in video_names:

    video_path = project_root / "videos" / video_name

    if not video_path.exists():
        print("Video not found:", video_name)
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Cannot open:", video_name)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    delay = max(1, int(1000 / fps))

    ok, frame = cap.read()
    if not ok:
        cap.release()
        continue

    frame_index = 0
    start_frame = None
    paused = False

    print("\nReviewing:", video_name)

    while True:

        display_frame = frame.copy()
        height, width = display_frame.shape[:2]

        # Resize preview for easier viewing
        scale = min(1000 / width, 650 / height, 1.0)
        display_frame = cv2.resize(
            display_frame, None,
            fx=scale, fy=scale
        )

        status = (
            f"Frame: {frame_index} | "
            f"Start: {start_frame} | "
            f"{'PAUSED' if paused else 'PLAYING'}"
        )

        cv2.putText(
            display_frame, status,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.imshow("Shot Annotation", display_frame)

        key = cv2.waitKey(0 if paused else delay) & 0xFF

        if key == ord("q"):
            stop_all = True
            break

        elif key == ord(" "):
            paused = not paused

        elif key == ord("s"):
            if start_frame is None:
                start_frame = frame_index
                print("Shot started:", start_frame)
            else:
                print(
                    f"Start already marked at frame {start_frame}. "
                    "Press R to clear it before marking a different start."
                )

        elif key == ord("r"):
            start_frame = None
            print("Pending start cleared. Saved annotations are unchanged.")

        elif key in [ord("m"), ord("x"), ord("u")]:

            if start_frame is None:
                print("Mark shot start first using S.")
                continue

            outcome = {
                ord("m"): "made",
                ord("x"): "missed",
                ord("u"): "unknown"
            }[key]

            # Reject a reversed range after stepping backwards.
            if frame_index < start_frame:
                print("End frame is before start frame. Check the marked start.")
                continue

            # Reject overlapping annotations when revisiting saved shots.
            # This assumes one active shooting attempt at a time.
            overlaps_saved_shot = any(
                row["video_id"] == video_name
                and start_frame <= int(row["end_frame"])
                and frame_index >= int(row["start_frame"])
                for row in records
            )

            if overlaps_saved_shot:
                print(
                    "This range overlaps a saved shot. "
                    "Nothing was added. Press S at the next unlabelled shot."
                )
                continue

            shot_id = max(
                (int(row["shot_id"]) for row in records),
                default=0,
            ) + 1

            records.append({
                "shot_id": shot_id,
                "session_id": annotation_session_id,
                "video_id": video_name,
                "start_frame": start_frame,
                "end_frame": frame_index,
                "outcome": outcome,
                "label_source": "manual_video_review"
            })

            save_records()

            print(
                f"Shot {shot_id}: {outcome} "
                f"({start_frame} - {frame_index})"
            )

            start_frame = None

        elif key in [ord("a"), ord("d")]:
            step = -1 if key == ord("a") else 1
            target = max(0, frame_index + step)

            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, new_frame = cap.read()

            if ok:
                frame = new_frame
                frame_index = target
                paused = True

            continue

        if not paused:
            ok, new_frame = cap.read()

            if not ok:
                break

            frame = new_frame
            frame_index = int(
                cap.get(cv2.CAP_PROP_POS_FRAMES)
            ) - 1

    cap.release()

    if stop_all:
        break

cv2.destroyAllWindows()
save_records()

print("\nAnnotation saved to:", output_csv)
print("Total annotated shots:", len(records))