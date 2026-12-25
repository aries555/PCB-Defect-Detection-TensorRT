import os
from ultralytics import YOLO


def main():
    # 使用 Ultralytics 内置的 P2 小目标架构，并迁移 yolo11n 预训练权重
    model = YOLO("yolo11n-p2.yaml").load("yolo11n.pt")

    run_dir = os.path.abspath("runs")
    results = model.train(
        data="datasets/full/pcb_full.yaml",
        epochs=80,
        imgsz=640,
        batch=8,
        device=0,
        workers=0,
        cache="ram",
        seed=42,
        patience=25,
        project=run_dir,
        name="exp2_p2_640",
        exist_ok=True,
    )

    best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
    best_model = YOLO(best_pt)
    metrics = best_model.val(data="datasets/full/pcb_full.yaml", imgsz=640, batch=16, device=0)

    p, r, map50, map5095 = metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map
    print("\n================ Exp 2 (YOLO11n + P2小目标头 @ 640) ================")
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
