import time
import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from tqdm import tqdm
from ultralytics import YOLO

NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
TILE, STRIDE, EDGE = 640, 480, 4
IOU_THS = np.linspace(0.5, 0.95, 10)
trapz = getattr(np, "trapezoid", None) or np.trapz


def get_grid(length):
    if length <= TILE:
        return [0]
    c = list(range(0, length - TILE + 1, STRIDE))
    if c[-1] + TILE < length:
        c.append(length - TILE)
    return c


def load_gt(img_path, w, h):
    lbl = img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
    boxes, cls = [], []
    with open(lbl, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) != 5:
                continue
            c, xc, yc, bw, bh = int(p[0]), *map(float, p[1:])
            boxes.append([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
            cls.append(c)
    return np.array(boxes, dtype=np.float32).reshape(-1, 4), np.array(cls, dtype=np.int64)


def unpack(r):
    b = r.boxes
    return (b.xyxy.cpu().numpy().astype(np.float32),
            b.conf.cpu().numpy().astype(np.float32),
            b.cls.cpu().numpy().astype(np.int64))


# 方法 A：Exp 1，整张大图直接缩放到 640
def predict_full(model, img):
    r = model.predict(img, imgsz=640, conf=0.001, iou=0.6, max_det=300, verbose=False)[0]
    return unpack(r)


# 方法 B：Exp 3，滑窗切图 → 坐标还原 → 去重
def predict_tiled(model, img):
    h, w = img.shape[:2]
    crops, offsets = [], []
    for y0 in get_grid(h):  # ★① 全部切块（不抽样）
        for x0 in get_grid(w):
            crops.append(img[y0:y0 + TILE, x0:x0 + TILE])
            offsets.append((x0, y0))

    all_b, all_s, all_c = [], [], []
    for i in range(0, len(crops), 32):
        results = model.predict(crops[i:i + 16], imgsz=640, conf=0.001, iou=0.6, max_det=300, verbose=False)
        for r, (x0, y0) in zip(results, offsets[i:i + 32]):
            b, s, c = unpack(r)
            th, tw = r.orig_shape
            keep = np.ones(len(b), dtype=bool)  # ★③-1 删掉碰到小块"内侧切线"的半截框
            if x0 > 0:
                keep &= b[:, 0] > EDGE
            if y0 > 0:
                keep &= b[:, 1] > EDGE
            if x0 + tw < w:
                keep &= b[:, 2] < tw - EDGE
            if y0 + th < h:
                keep &= b[:, 3] < th - EDGE
            b = b[keep] + np.array([x0, y0, x0, y0], dtype=np.float32)  # ★② 坐标还原回大图
            all_b.append(b);
            all_s.append(s[keep]);
            all_c.append(c[keep])

    b, s, c = np.concatenate(all_b), np.concatenate(all_s), np.concatenate(all_c)
    if len(b) == 0:
        return b, s, c
    keep = batched_nms(torch.from_numpy(b), torch.from_numpy(s),  # ★③-2 NMS 合并重复框
                       torch.from_numpy(c), 0.5).numpy()[:300]
    return b[keep], s[keep], c[keep]


def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(pb, ps, pc, gb, gc):
    """判卷：每个预测框是否命中一个还没被认领的真实瑕疵（同类别 + IoU 达标）"""
    tp = np.zeros((len(pb), len(IOU_THS)), dtype=bool)
    if len(pb) == 0 or len(gb) == 0:
        return tp
    iou = box_iou(pb, gb)
    iou[pc[:, None] != gc[None, :]] = 0
    order = np.argsort(-ps)
    for j, t in enumerate(IOU_THS):
        used = np.zeros(len(gb), dtype=bool)
        for i in order:
            cand = np.where((iou[i] >= t) & ~used)[0]
            if len(cand):
                used[cand[np.argmax(iou[i, cand])]] = True
                tp[i, j] = True
    return tp


def compute_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return trapz(np.interp(x, mrec, mpre), x)


def summarize(tp, conf, pcls, gcls):  # ★④ 两个方法共用这一套打分代码
    ap = np.zeros((len(NAMES), len(IOU_THS)))
    for c in range(len(NAMES)):
        n_gt = int((gcls == c).sum())
        m = pcls == c
        if n_gt == 0 or m.sum() == 0:
            continue
        order = np.argsort(-conf[m])
        t = tp[m][order].astype(np.float64)
        ctp, cfp = t.cumsum(0), (1 - t).cumsum(0)
        rec, prec = ctp / n_gt, ctp / (ctp + cfp)
        for j in range(len(IOU_THS)):
            ap[c, j] = compute_ap(rec[:, j], prec[:, j])
    sel = conf >= 0.25  # 产线常用置信度阈值 0.25
    hit = int(tp[sel, 0].sum())
    n_pred = int(sel.sum())
    return {
        "P": hit / max(n_pred, 1), "R": hit / len(gcls),
        "FP": n_pred - hit, "map50": ap[:, 0].mean(), "map": ap.mean(), "ap50": ap[:, 0],
    }


def main():
    with open("datasets/full/val.txt", "r", encoding="utf-8") as f:
        val = [l.strip() for l in f if l.strip()]

    methods = [
        ("Exp1 整图缩放640", YOLO("runs/detect/runs/exp1_baseline_640/weights/best.pt"), predict_full),
        ("Exp3 滑窗切图   ", YOLO("runs/exp3_tiled_640/weights/best.pt"), predict_tiled),
    ]
    rows = []
    for name, model, fn in methods:
        fn(model, cv2.imread(val[0]))  # 预热 GPU，避免第一张图计时偏慢
        tps, confs, pcls, gcls, t_total = [], [], [], [], 0.0
        for p in tqdm(val, desc=name):
            img = cv2.imread(p)
            h, w = img.shape[:2]
            gb, gc = load_gt(p, w, h)
            torch.cuda.synchronize();
            t0 = time.time()
            pb, ps, pc = fn(model, img)
            torch.cuda.synchronize();
            t_total += time.time() - t0
            tps.append(match(pb, ps, pc, gb, gc));
            confs.append(ps);
            pcls.append(pc);
            gcls.append(gc)
        res = summarize(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(gcls))
        res["ms"] = t_total / len(val) * 1000
        rows.append((name, res))

    print(f"\n========== 152 张完整大图（3 块未见过的电路板，共 768 个瑕疵）==========")
    print(f"{'方法':<16}{'精确率P':>9}{'召回率R':>9}{'漏检率':>9}{'误报框数':>9}{'mAP50':>9}{'mAP50-95':>10}{'耗时/张':>10}")
    for name, r in rows:
        print(f"{name:<16}{r['P'] * 100:>8.1f}%{r['R'] * 100:>8.1f}%{(1 - r['R']) * 100:>8.1f}%{r['FP']:>9d}"
              f"{r['map50'] * 100:>8.1f}%{r['map'] * 100:>9.1f}%{r['ms']:>8.1f}ms")
    print("\n各类别 mAP@0.5:")
    for i, n in enumerate(NAMES):
        print(f"  - {n:<16}: " + " | ".join(f"{name.strip()} {r['ap50'][i] * 100:5.1f}%" for name, r in rows))


if __name__ == "__main__":
    main()
