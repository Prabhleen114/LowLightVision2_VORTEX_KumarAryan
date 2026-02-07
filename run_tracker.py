import os
from ultralytics import YOLO

DATASET = "dataset_video"
RESULTS = "results"
MODEL_PATH = "yolov8s.pt"

os.makedirs(RESULTS, exist_ok=True)

model = YOLO(MODEL_PATH)

for video in sorted(os.listdir(DATASET)):
    img_dir = os.path.join(DATASET, video, "imgs")
    if not os.path.isdir(img_dir):
        continue

    print(f"\n▶ Processing {video}")

    save_dir = os.path.join(RESULTS, video)
    os.makedirs(save_dir, exist_ok=True)
    out_txt = os.path.join(save_dir, "groundtruth_rect.txt")

    results = model.track(
        source=img_dir,
        tracker="bytetrack.yaml",
        persist=True,
        conf=0.10,   
        iou=0.70,    
        stream=True
    )

    last_box = None
    missing_count = 0
    MAX_MISSING = 30   #  30 frames

    with open(out_txt, "w") as f:
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                if last_box is not None and missing_count < MAX_MISSING:
                    x, y, w, h = last_box
                    f.write(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f}\n")
                    missing_count += 1
                else:
                    f.write("0 0 1 1\n")
                continue

            # Detection found
            box = r.boxes.xywh[0].cpu().numpy()
            last_box = box
            missing_count = 0

            x, y, w, h = box
            f.write(f"{x:.2f} {y:.2f} {w:.2f} {h:.2f}\n")

print("\n Tracking finished")
