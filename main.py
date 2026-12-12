
from ml.detection.detector import VideoObjectDetector


def main():

    # Provide your video path here
    video_path = r"SAMPLE VIDEOS\39767-423345461_medium.mp4"

    detector = VideoObjectDetector(
        model_name="yolo11n.pt",
        confidence=0.35
    )

    result = detector.process_video(
        video_path=video_path,
        output_path="outputs/annotated_video.mp4",
        metadata_path="outputs/detections.json"
    )

    print("\nFinal Result:")
    print(result)


if __name__ == "__main__":
    main()
