import os
from ultralytics import YOLO


def main():
    model = YOLO("yolo11n.pt")
    run_dir = os.path.abspath("runs")
    model.train(
        data="datasets/tiled_640/pcb_tiled.yaml",
        epochs=60,
        imgsz=640,
        batch=16,
        device=0,
        workers=0,
        cache="ram",
        seed=42,
        patience=20,
        # PCB 电路板对称性强，开启上下左右翻转与轻度亮度/对比度增强模拟产线打光变化
        flipud=0.5,
        fliplr=0.5,
        hsv_v=0.3,
        project=run_dir,
        name="exp3_tiled_640",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
