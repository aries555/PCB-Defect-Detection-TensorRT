import os
import random
import shutil
from pathlib import Path
import cv2
from tqdm import tqdm

random.seed(42)

TILE_SIZE = 640
STRIDE = 480  # 25% 重叠 (160px > 最大缺陷尺寸，防止边缘切碎)
MIN_KEEP_RATIO = 0.6
NEG_RATIO = 0.35  # 每 1 张正样本块配 0.35 张纯背景负样本块，抑制工业过杀率


def get_grid(length, tile_size, stride):
    if length <= tile_size:
        return [0]
    coords = list(range(0, length - tile_size + 1, stride))
    if coords[-1] + tile_size < length:
        coords.append(length - tile_size)
    return coords


def load_labels(lbl_path, img_w, img_h):
    boxes = []
    if not os.path.exists(lbl_path):
        return boxes
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            c = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = (xc - bw / 2) * img_w
            y1 = (yc - bh / 2) * img_h
            x2 = (xc + bw / 2) * img_w
            y2 = (yc + bh / 2) * img_h
            boxes.append((c, x1, y1, x2, y2))
    return boxes


def process_split(txt_file, out_dir, split_name):
    img_out = os.path.join(out_dir, "images", split_name)
    lbl_out = os.path.join(out_dir, "labels", split_name)
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(lbl_out, exist_ok=True)

    with open(txt_file, "r", encoding="utf-8") as f:
        img_paths = [l.strip() for l in f if l.strip()]

    pos_tiles = []
    neg_tiles = []

    for img_path in tqdm(img_paths, desc=f"切图 {split_name}"):
        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        base = os.path.splitext(os.path.basename(img_path))[0]
        # ★ Windows 适配：先统一斜杠再替换 images -> labels
        norm_path = img_path.replace("\\", "/")
        lbl_path = norm_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        gt_boxes = load_labels(lbl_path, w, h)

        xs = get_grid(w, TILE_SIZE, STRIDE)
        ys = get_grid(h, TILE_SIZE, STRIDE)

        for y0 in ys:
            for x0 in xs:
                x1_t, y1_t = x0, y0
                x2_t, y2_t = min(x0 + TILE_SIZE, w), min(y0 + TILE_SIZE, h)
                tw, th = x2_t - x1_t, y2_t - y1_t

                tile_labels = []
                for c, bx1, by1, bx2, by2 in gt_boxes:
                    ix1, iy1 = max(bx1, x1_t), max(by1, y1_t)
                    ix2, iy2 = min(bx2, x2_t), min(by2, y2_t)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    orig_area = max((bx2 - bx1) * (by2 - by1), 1.0)
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    if inter_area / orig_area < MIN_KEEP_RATIO:
                        continue
                    # 转成子图相对坐标 (YOLO 格式)
                    nx = ((ix1 + ix2) / 2.0 - x1_t) / tw
                    ny = ((iy1 + iy2) / 2.0 - y1_t) / th
                    nw = (ix2 - ix1) / tw
                    nh = (iy2 - iy1) / th
                    tile_labels.append(f"{c} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")

                tile_name = f"{base}_x{x0}_y{y0}"
                if tile_labels:
                    pos_tiles.append((img_path, x1_t, y1_t, x2_t, y2_t, tile_name, tile_labels))
                else:
                    neg_tiles.append((img_path, x1_t, y1_t, x2_t, y2_t, tile_name, []))

    random.shuffle(neg_tiles)
    keep_neg = neg_tiles[: int(len(pos_tiles) * NEG_RATIO)]
    all_tiles = pos_tiles + keep_neg

    # 按原图分组保存，减少磁盘重复读图
    by_img = {}
    for item in all_tiles:
        by_img.setdefault(item[0], []).append(item)

    for img_path, items in tqdm(by_img.items(), desc=f"保存 {split_name} 切片"):
        img = cv2.imread(img_path)
        for _, x1_t, y1_t, x2_t, y2_t, tile_name, tile_labels in items:
            crop = img[y1_t:y2_t, x1_t:x2_t]
            cv2.imwrite(os.path.join(img_out, tile_name + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(os.path.join(lbl_out, tile_name + ".txt"), "w", encoding="utf-8") as f:
                if tile_labels:
                    f.write("\n".join(tile_labels) + "\n")

    print(f"[{split_name}] 正样本切片: {len(pos_tiles)} | 保留纯背景负样本切片: {len(keep_neg)} | 总计: {len(all_tiles)}")


def main():
    out_dir = os.path.abspath("datasets/tiled_640")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)

    process_split("datasets/full/train.txt", out_dir, "train")
    process_split("datasets/full/val.txt", out_dir, "val")

    # ★ Windows 适配：YAML 里统一写正斜杠，避免 \tiled_640 被当成 \t 转义
    yaml_root = Path(out_dir).as_posix()
    yaml_text = f"""path: {yaml_root}
train: images/train
val: images/val
nc: 6
names:
  0: missing_hole
  1: mouse_bite
  2: open_circuit
  3: short
  4: spur
  5: spurious_copper
"""
    yaml_path = os.path.join(out_dir, "pcb_tiled.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_text)
    print(f"切图数据集全部就绪: {yaml_path}")


if __name__ == "__main__":
    main()