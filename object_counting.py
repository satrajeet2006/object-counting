import subprocess
subprocess.run(["pip", "install", "opencv-python", "ultralytics", "supervision"], check=True)

import cv2
import supervision as sv
from ultralytics import YOLO


# ── 1. Model ──────────────────────────────────────────────────────────────────
def load_model(model_path: str, confidence: float):
    model = YOLO(model_path)
    return model, confidence


# ── 2. Stream ─────────────────────────────────────────────────────────────────
def init_stream(source: int = 0):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("Unable to open camera")
    return cap


# ── 3. Annotators ─────────────────────────────────────────────────────────────
def init_annotators():
    box_annotator   = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    trace_annotator = sv.TraceAnnotator()
    line_annotator  = sv.LineZoneAnnotator()
    return box_annotator, label_annotator, trace_annotator, line_annotator


# ── 4. Tracker ────────────────────────────────────────────────────────────────
def init_tracker():
    return sv.ByteTrack()


# ── 5. Counting line ──────────────────────────────────────────────────────────
def init_line_zone(frame_width: int = 640, frame_height: int = 480):
    start = sv.Point(frame_width // 2, 0)
    end   = sv.Point(frame_width // 2, frame_height)
    return sv.LineZone(start=start, end=end)


# ── 6. Visualise one frame ────────────────────────────────────────────────────
def visualise(frame, detections, labels, line_zone,
              box_annotator, label_annotator, trace_annotator, line_annotator):
    annotated = box_annotator.annotate(frame.copy(), detections=detections)
    annotated = trace_annotator.annotate(annotated, detections=detections)
    annotated = label_annotator.annotate(annotated, detections=detections, labels=labels)
    annotated = line_annotator.annotate(annotated, line_counter=line_zone)

    cv2.putText(annotated, f"Entering: {line_zone.in_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(annotated, f"Exiting:  {line_zone.out_count}",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return annotated


# ── 7. Main ───────────────────────────────────────────────────────────────────
def main():
    model, confidence = load_model("yolo26n.pt", confidence=0.5)
    cap               = init_stream(source=0) # 0 for webcam or "path-to-video" for local file
    tracker           = init_tracker()
    line_zone         = init_line_zone(frame_width=640, frame_height=480)
    box_ann, lbl_ann, trace_ann, line_ann = init_annotators()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detect
        results    = model(frame)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = detections[detections.confidence >= confidence]

        # track
        detections = tracker.update_with_detections(detections)

        # count line crossings
        line_zone.trigger(detections)

        labels = [
            f"#{tracker_id} {model.names[cls]}"
            for cls, tracker_id in zip(detections.class_id, detections.tracker_id)
        ]

        # draw and show
        annotated = visualise(frame, detections, labels, line_zone,
                              box_ann, lbl_ann, trace_ann, line_ann)
        cv2.imshow("Tracking", annotated)

        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()