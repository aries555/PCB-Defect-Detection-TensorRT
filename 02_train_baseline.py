from ultralytics import YOLO


def main():
    # 使用工业边缘部署最热门的轻量化模型 YOLO11n (~2.6M 参数)
    model = YOLO("yolo11n.pt")

    model.train(
        data="datasets/full/pcb_full.yaml",
        epochs=80,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        cache="ram",
        seed=42,
        patience=25,
        project="runs",
        name="exp1_baseline_640",
        exist_ok=True,
    )

    # 加载最佳权重在 152 张未见板型验证集上做正式评测
    best_model = YOLO("runs/detect/runs/exp1_baseline_640/weights/best.pt")
    metrics = best_model.val(data="datasets/full/pcb_full.yaml", imgsz=640, batch=16, device=0)

    p = metrics.box.mp
    r = metrics.box.mr
    map50 = metrics.box.map50
    map5095 = metrics.box.map

    print("\n================ Exp 1 (Baseline: YOLO11n @ 640) ================")
    print(f"Precision (精确率)        : {p * 100:.2f}%  (误报/过杀率 ≈ {(1 - p) * 100:.2f}%)")
    print(f"Recall    (召回率)        : {r * 100:.2f}%  (漏检率     = {(1 - r) * 100:.2f}%)")
    print(f"mAP@0.5                   : {map50 * 100:.2f}%")
    print(f"mAP@0.5:0.95              : {map5095 * 100:.2f}%")
    print("\n各类别 mAP@0.5:")
    names = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
    for name, ap50 in zip(names, metrics.box.ap50):
        print(f"  - {name:<18}: {ap50 * 100:.2f}%")


if __name__ == "__main__":
    main()
