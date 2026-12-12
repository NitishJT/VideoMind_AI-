
import cv2
import json
import os

from ultralytics import YOLO


class VideoObjectDetector:

    def __init__(
        self,
        model_name="yolo11n.pt",
        confidence=0.35
    ):
        """
        Initialize YOLO11 object detector.
        """

        self.model = YOLO(model_name)
        self.confidence = confidence

        print("YOLO11 Model Loaded Successfully!")

    def process_video(
        self,
        video_path,
        output_path="outputs/annotated_video.mp4",
        metadata_path="outputs/detections.json"
    ):

        if not os.path.exists(video_path):
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        os.makedirs(os.path.dirname(metadata_path) or ".", exist_ok=True)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Unable to open video.")

        # Video metadata
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video FPS: {fps}")
        print(f"Resolution: {width}x{height}")
        print(f"Total Frames: {total_frames}")

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        out = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not out.isOpened():
            cap.release()
            raise RuntimeError("Unable to create output video.")

        frame_number = 0
        detection_records = []

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Timestamp in seconds
            timestamp = frame_number / fps

            # YOLO inference
            results = self.model.predict(
                source=frame,
                conf=self.confidence,
                verbose=False
            )

            result = results[0]

            frame_detections = []

            # Extract detection information
            if result.boxes is not None:

                for box in result.boxes:

                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().tolist()
                    )

                    confidence = float(
                        box.conf[0].cpu()
                    )

                    class_id = int(
                        box.cls[0].cpu()
                    )

                    class_name = self.model.names[class_id]

                    detection = {
                        "class": class_name,
                        "class_id": class_id,
                        "confidence": round(confidence, 4),
                        "bbox": [
                            round(x1, 2),
                            round(y1, 2),
                            round(x2, 2),
                            round(y2, 2)
                        ]
                    }

                    frame_detections.append(detection)

            # Store frame metadata
            detection_records.append({
                "frame_number": frame_number,
                "timestamp": round(timestamp, 3),
                "objects": frame_detections
            })

            # Generate annotated frame
            annotated_frame = result.plot()

            out.write(annotated_frame)

            frame_number += 1

            if frame_number % 100 == 0:
                print(
                    f"Processed {frame_number}/{total_frames} frames"
                )

        cap.release()
        out.release()

        # Save detection metadata
        with open(metadata_path, "w") as file:
            json.dump(
                detection_records,
                file,
                indent=4
            )

        print("\nProcessing completed!")
        print(f"Annotated video: {output_path}")
        print(f"Detection metadata: {metadata_path}")

        return {
            "processed_frames": frame_number,
            "output_video": output_path,
            "metadata": metadata_path
        }
