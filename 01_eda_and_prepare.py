from collections import Counter
from pathlib import Path
import cv2
import numpy as np

# ==================== 1. 路径与类别定义 ====================
ROOT = Path("raw_data").resolve()
IMG_DIR = ROOT / "images"
LBL_DIR = ROOT / "labels"
NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]


def read_split(txt_path: Path):
    """读取 ImageSets 里的按板划分清单"""
    return [line.strip() for line in txt_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def analyze_split(img_names, split_name: str):
    """统计图片分辨率、电路板编号、缺陷尺寸以及缩放到 640x640 后的小目标占比"""
    boards = set()
    sizes = []
    cls_cnt = Counter()
    box_px_w, box_px_h = [], []
    box_640_w, box_640_h = [], []
    area_ratios = []
    valid_paths = []

    for name in img_names:
        img_path = IMG_DIR / name
        lbl_path = LBL_DIR / (Path(name).stem + ".txt")
        if not img_path.exists() or not lbl_path.exists():
            continue

        # 用 as_posix() 写成正斜杠路径，防止 Windows 反斜杠在 YAML 里被当成转义符
        valid_paths.append(img_path.as_posix())
        # 文件名格式如 01_missing_hole_01.jpg，第一段 01 就是电路板编号
        boards.add(name.split("_")[0])

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        sizes.append((w, h))

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            c, xc, yc, bw, bh = int(parts[0]), *map(float, parts[1:])
            cls_cnt[NAMES[c]] += 1
            box_px_w.append(bw * w)
            box_px_h.append(bh * h)
            box_640_w.append(bw * 640)
            box_640_h.append(bh * 640)
            area_ratios.append(bw * bh * 100.0)

    total_boxes = len(box_px_w)
    small_32 = sum(1 for sw, sh in zip(box_640_w, box_640_h) if sw * sh < 32 * 32)
    tiny_16 = sum(1 for sw, sh in zip(box_640_w, box_640_h) if sw * sh < 16 * 16)

    print(f"\n===== {split_name} 数据分析报告 =====")
    print(f"图片数量: {len(valid_paths)} 张 | 电路板编号: {sorted(boards)}")
    ws, hs = zip(*sizes)
    print(f"原图分辨率: 宽 {min(ws)}~{max(ws)} (中位 {int(np.median(ws))}) x 高 {min(hs)}~{max(hs)} (中位 {int(np.median(hs))})")
    print(f"标注缺陷总数: {total_boxes} 个 (平均每图 {total_boxes / len(valid_paths):.2f} 个)")
    print(f"各类缺陷分布: {dict(cls_cnt)}")
    print(f"原图缺陷尺寸(中位数): {np.median(box_px_w):.1f} x {np.median(box_px_h):.1f} px")
    print(f"缺陷占整图面积比例(中位数): {np.median(area_ratios):.4f}%")
    print("若直接缩放到 640x640:")
    print(f"  - 缩放后缺陷尺寸(中位数): {np.median(box_640_w):.1f} x {np.median(box_640_h):.1f} px")
    print(f"  - 沦为 COCO 小目标 (<32x32 px) 占比: {small_32 / total_boxes * 100:.1f}%")
    print(f"  - 沦为极小目标 (<16x16 px) 占比    : {tiny_16 / total_boxes * 100:.1f}%")
    return valid_paths, boards


def main():
    out_dir = Path("datasets/full").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 读取按电路板编号隔离的划分清单（防同板泄漏）
    train_names = read_split(ROOT / "ImageSets" / "train_board.txt")
    val_names = read_split(ROOT / "ImageSets" / "val_board.txt")

    train_paths, train_boards = analyze_split(train_names, "TRAIN (按板划分)")
    val_paths, val_boards = analyze_split(val_names, "VAL (按板划分)")

    print(f"\n防泄漏校验: Train 与 Val 重叠板型数量 = {len(train_boards & val_boards)} (0 代表完全无泄漏!)")

    train_txt = out_dir / "train.txt"
    val_txt = out_dir / "val.txt"
    train_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(val_paths) + "\n", encoding="utf-8")

    yaml_text = f"""train: {train_txt.as_posix()}
val: {val_txt.as_posix()}
nc: 6
names:
  0: missing_hole
  1: mouse_bite
  2: open_circuit
  3: short
  4: spur
  5: spurious_copper
"""
    yaml_path = out_dir / "pcb_full.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    print(f"已生成本地 Windows 配置文件: {yaml_path}")


if __name__ == "__main__":
    main()
