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

        # Training
        epochs=50,

        # Image size
        imgsz=640,

        # RTX 2050 4GB
        batch=2,

        # GPU
        device=device,

        # Windows
        workers=2,

        # Project output
        project="outputs",
        name="construction_yolo",

        # Save best model
        save=True,

        # Validate after each epoch
        val=True,

        # Cache disabled to save RAM
        cache=False
    )

    print("\nTraining completed.")
    print("Best model should be located at:")
    print("outputs/construction_yolo/weights/best.pt")


if __name__ == "__main__":
    main()