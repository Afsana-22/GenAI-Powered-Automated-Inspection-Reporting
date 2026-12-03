from ultralytics import YOLO
import torch

def main():

    print("=" * 60)
    print("CONSTRUCTION SITE YOLO TRAINING")
    print("=" * 60)

    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        device = 0
    else:
        print("WARNING: CUDA is not available.")
        device = "cpu"

    model = YOLO("yolov8n.pt")

    results = model.train(
        data="datasets/data.yaml",

        epochs=50,

        imgsz=640,

        batch=2,

        device=device,

        workers=2,

        project="outputs",
        name="construction_yolo",

        save=True,

        val=True,

        cache=False
    )

    print("\nTraining completed.")
    print("Best model should be located at:")
    print("outputs/construction_yolo/weights/best.pt")

if __name__ == "__main__":
    main()