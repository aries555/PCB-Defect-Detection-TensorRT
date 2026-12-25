import time
import cv2
import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch
from torchvision.ops import batched_nms
from tqdm import tqdm
from ultralytics import YOLO

NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
TILE, STRIDE, EDGE = 640, 480, 4
IOU_THS = np.linspace(0.5, 0.95, 10)
trapz = getattr(np, "trapezoid", None) or np.trapz

PT_PATH = "runs/exp3_tiled_640/weights/best.pt"
ONNX_PATH = "deploy/pcb_yolo11n_tiled.onnx"
TRT_FP32_PATH = "deploy/pcb_yolo11n_tiled_fp32.engine"
TRT_FP16_PATH = "deploy/pcb_yolo11n_tiled_fp16.engine"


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


class PyTorchRunner:
    def __init__(self, pt_path):
        self.model = YOLO(pt_path).model.fuse().to("cuda").eval()

    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.model(x_cuda)
            return out[0] if isinstance(out, (tuple, list)) else out


class OnnxGpuRunner:
    def __init__(self, onnx_path):
        self.sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        self.out_buf = torch.empty((32, 10, 8400), dtype=torch.float32, device="cuda")

    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        b = x_cuda.shape[0]
        x_cuda = x_cuda.contiguous()
        # 同步 PyTorch 默认流，确保预处理写入显存完毕后再交由 ORT CUDA 流读取
        torch.cuda.current_stream().synchronize()
        out_view = self.out_buf[:b]
        io = self.sess.io_binding()
        io.bind_input(
            name=self.in_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=tuple(x_cuda.shape),
            buffer_ptr=int(x_cuda.data_ptr()),
        )
        io.bind_output(
            name=self.out_name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32,
            shape=(b, 10, 8400),
            buffer_ptr=int(out_view.data_ptr()),
        )
        self.sess.run_with_iobinding(io)
        io.synchronize_outputs()
        return out_view


class TensorRTRunner:
    """原生 TensorRT 推理引擎：显存预分配 + 独立 CUDA Stream + 跨流同步 + 异步执行 execute_async_v3"""
    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.stream = torch.cuda.Stream()
        # 显存预分配（最大 Batch=32）
        self.out_buf = torch.empty((32, 10, 8400), dtype=torch.float32, device="cuda")

    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        b = x_cuda.shape[0]
        x_cuda = x_cuda.contiguous()
        out_view = self.out_buf[:b]
        self.context.set_input_shape(self.in_name, tuple(x_cuda.shape))
        self.context.set_tensor_address(self.in_name, int(x_cuda.data_ptr()))
        self.context.set_tensor_address(self.out_name, int(out_view.data_ptr()))
        # 关键同步：等待 PyTorch 默认流完成输入张量写入，再在独立流异步执行推理
        cur_stream = torch.cuda.current_stream()
        self.stream.wait_stream(cur_stream)
        self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        cur_stream.wait_stream(self.stream)
        return out_view


def decode_tiled_outputs(preds: torch.Tensor, offsets, img_w: int, img_h: int, conf_thres: float = 0.001):
    """GPU 端快速解码 -> 单块 NMS -> 切线半截框过滤 -> 坐标还原 -> 全局 NMS"""
    preds = preds.transpose(1, 2)  # [B, 8400, 10]
    all_b, all_s, all_c = [], [], []

    for i, (x0, y0) in enumerate(offsets):
        p = preds[i]
        scores, cls_ids = p[:, 4:].max(dim=1)
        mask = scores > conf_thres
        if not mask.any():
            continue
        p_sel = p[mask, :4]
        s_sel = scores[mask]
        c_sel = cls_ids[mask]

        cx, cy, bw, bh = p_sel[:, 0], p_sel[:, 1], p_sel[:, 2], p_sel[:, 3]
        boxes = torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=1)

        keep = batched_nms(boxes, s_sel, c_sel, 0.6)[:300]
        boxes, s_sel, c_sel = boxes[keep], s_sel[keep], c_sel[keep]

        edge_keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
        if x0 > 0:
            edge_keep &= boxes[:, 0] > EDGE
        if y0 > 0:
            edge_keep &= boxes[:, 1] > EDGE
        if x0 + TILE < img_w:
            edge_keep &= boxes[:, 2] < TILE - EDGE
        if y0 + TILE < img_h:
            edge_keep &= boxes[:, 3] < TILE - EDGE

        if not edge_keep.any():
            continue
        boxes = boxes[edge_keep]
        boxes[:, [0, 2]] += x0
        boxes[:, [1, 3]] += y0
        all_b.append(boxes)
        all_s.append(s_sel[edge_keep])
        all_c.append(c_sel[edge_keep])

    if not all_b:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    b = torch.cat(all_b, dim=0)
    s = torch.cat(all_s, dim=0)
    c = torch.cat(all_c, dim=0)
    keep = batched_nms(b, s, c, 0.5)[:300]
    return b[keep].cpu().numpy(), s[keep].cpu().numpy(), c[keep].cpu().numpy()


def predict_full_board(runner, img: np.ndarray):
    """GPU 端零冗余切图优化：整图仅拷贝一次到显存 -> GPU 端 BGR2RGB + 归一化 + 滑窗切片 -> 批量推理 -> 全局 NMS"""
    h, w = img.shape[:2]
    xs, ys = get_grid(w), get_grid(h)
    offsets = [(x0, y0) for y0 in ys for x0 in xs]

    # 整图只做一次 H2D 传输（相比先在 CPU 切 25 块重叠图，PCIe 拷贝量减半且消除 CPU 内存拼接开销）
    img_gpu = torch.from_numpy(img).to("cuda", non_blocking=True)
    img_nchw = img_gpu[..., [2, 1, 0]].permute(2, 0, 1).float().div_(255.0)
    tiles_gpu = torch.stack([img_nchw[:, y0 : y0 + TILE, x0 : x0 + TILE] for (x0, y0) in offsets], dim=0)

    n = len(offsets)
    if n <= 32:
        preds = runner(tiles_gpu)
    else:
        chunks = [runner(tiles_gpu[i : i + 32]).clone() for i in range(0, n, 32)]
        preds = torch.cat(chunks, dim=0)
    return decode_tiled_outputs(preds, offsets, w, h, conf_thres=0.001)


def box_iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(pb, ps, pc, gb, gc):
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


def summarize(tp, conf, pcls, gcls):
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
    sel = conf >= 0.25
    hit = int(tp[sel, 0].sum())
    n_pred = int(sel.sum())
    return {
        "P": hit / max(n_pred, 1),
        "R": hit / len(gcls),
        "FP": n_pred - hit,
        "map50": ap[:, 0].mean(),
        "map": ap.mean(),
    }


def benchmark_pure_forward(runner, batch_size: int, warmup: int = 20, iters: int = 100):
    x = torch.randn((batch_size, 3, 640, 640), dtype=torch.float32, device="cuda")
    for _ in range(warmup):
        _ = runner(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = runner(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def main():
    with open("datasets/full/val.txt", "r", encoding="utf-8") as f:
        val_paths = [l.strip() for l in f if l.strip()]

    print("预加载 152 张未见板型验证大图到内存...")
    val_items = []
    for p in val_paths:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        gb, gc = load_gt(p, w, h)
        val_items.append((img, gb, gc))

    runners = [
        ("PyTorch FP32   ", PyTorchRunner(PT_PATH)),
        ("ONNXRuntime GPU", OnnxGpuRunner(ONNX_PATH)),
        ("TensorRT FP32  ", TensorRTRunner(TRT_FP32_PATH)),
        ("TensorRT FP16  ", TensorRTRunner(TRT_FP16_PATH)),
    ]

    pure_rows = []
    e2e_rows = []

    for name, runner in runners:
        ms_b1 = benchmark_pure_forward(runner, batch_size=1)
        ms_b25 = benchmark_pure_forward(runner, batch_size=25)
        pure_rows.append((name, ms_b1, ms_b25))

        for _ in range(5):
            predict_full_board(runner, val_items[0][0])
        tps, confs, pcls, gcls, t_infer = [], [], [], [], 0.0
        for img, gb, gc in tqdm(val_items, desc=f"端到端评测 {name.strip()}"):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pb, ps, pc = predict_full_board(runner, img)
            torch.cuda.synchronize()
            t_infer += time.perf_counter() - t0
            tps.append(match(pb, ps, pc, gb, gc))
            confs.append(ps)
            pcls.append(pc)
            gcls.append(gc)
        e2e_ms = t_infer / len(val_items) * 1000.0
        res = summarize(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(gcls))
        res["e2e_ms"] = e2e_ms
        res["fps"] = 1000.0 / e2e_ms
        e2e_rows.append((name, res))

    base_b1 = pure_rows[0][1]
    base_b25 = pure_rows[0][2]
    print("\n================ Part A: 纯模型推理速度对比 (GPU 同步, 100次平均) ================")
    print(f"{'推理引擎':<18}{'Batch=1 延迟':>14}{'加速比':>9}{'Batch=25(整板)延迟':>20}{'加速比':>9}{'折合切片FPS':>14}")
    for name, b1, b25 in pure_rows:
        print(f"{name:<18}{b1:>12.2f}ms{base_b1/b1:>8.2f}x{b25:>18.2f}ms{base_b25/b25:>8.2f}x{25000.0/b25:>13.1f}")

    base_e2e = e2e_rows[0][1]["e2e_ms"]
    print("\n================ Part B: 152 张完整大图端到端精度与速度 (GPU 零冗余切图 + 推理 + 全局 NMS) ================")
    print(f"{'推理引擎':<18}{'精确率P':>8}{'召回率R':>8}{'漏检率':>8}{'误报':>6}{'mAP50':>8}{'mAP50-95':>10}{'整图耗时':>10}{'整板FPS':>9}{'相对PT加速':>10}")
    for name, r in e2e_rows:
        print(
            f"{name:<18}{r['P']*100:>7.1f}%{r['R']*100:>7.1f}%{(1-r['R'])*100:>7.1f}%{r['FP']:>6d}"
            f"{r['map50']*100:>7.1f}%{r['map']*100:>9.1f}%{r['e2e_ms']:>8.1f}ms{r['fps']:>8.1f}{base_e2e/r['e2e_ms']:>9.2f}x"
        )


if __name__ == "__main__":
    main()
