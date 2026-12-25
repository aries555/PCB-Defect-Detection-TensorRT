import os
import time
import cv2
import numpy as np
import torch

# ★ Windows 适配 1：先加载 PyTorch 自带的 CUDA 12 / cuDNN 9 DLL，供 TensorRT 复用
_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.name == "nt" and os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")

import gradio as gr
import tensorrt as trt
from torchvision.ops import batched_nms
from ultralytics import YOLO

# ==================== 1. 基础配置 ====================
NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
CN_NAMES = ["漏孔", "鼠咬", "开路", "短路", "毛刺", "余铜"]
COLORS = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31),
    (255, 178, 29), (72, 249, 10), (0, 212, 255),
]
TILE, STRIDE, EDGE = 640, 480, 4

TRT_FP16_PATH = "deploy/pcb_yolo11n_tiled_fp16.engine"
PT_TILED_PATH = "runs/exp3_tiled_640/weights/best.pt"
PT_BASE_PATH = "runs/detect/runs/exp1_baseline_640/weights/best.pt"


def get_grid(length):
    if length <= TILE:
        return [0]
    coords = list(range(0, length - TILE + 1, STRIDE))
    if coords[-1] + TILE < length:
        coords.append(length - TILE)
    return coords


# ==================== 2. 推理引擎封装（启动时常驻显存） ====================
class TensorRTRunner:
    def __init__(self, engine_path):
        logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.in_name = self.engine.get_tensor_name(0)
        self.out_name = self.engine.get_tensor_name(1)
        self.stream = torch.cuda.Stream()
        self.out_buf = torch.empty((32, 10, 8400), dtype=torch.float32, device="cuda")

    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        b = x_cuda.shape[0]
        x_cuda = x_cuda.contiguous()
        out_view = self.out_buf[:b]
        self.context.set_input_shape(self.in_name, tuple(x_cuda.shape))
        self.context.set_tensor_address(self.in_name, int(x_cuda.data_ptr()))
        self.context.set_tensor_address(self.out_name, int(out_view.data_ptr()))
        cur_stream = torch.cuda.current_stream()
        self.stream.wait_stream(cur_stream)
        self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        cur_stream.wait_stream(self.stream)
        return out_view


class PyTorchRunner:
    def __init__(self, pt_path):
        self.model = YOLO(pt_path).model.fuse().to("cuda").eval()

    def __call__(self, x_cuda: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.model(x_cuda)
            return out[0] if isinstance(out, (tuple, list)) else out


print("正在加载模型到 RTX 4060 显存并预热...", flush=True)
trt_runner = TensorRTRunner(TRT_FP16_PATH)
pt_tiled_runner = PyTorchRunner(PT_TILED_PATH)
base_yolo = YOLO(PT_BASE_PATH) if os.path.exists(PT_BASE_PATH) else None

_dummy = torch.zeros((4, 3, 640, 640), dtype=torch.float32, device="cuda")
_ = trt_runner(_dummy)
_ = pt_tiled_runner(_dummy)
torch.cuda.synchronize()
print("模型加载与预热完成！", flush=True)


# ==================== 3. 核心检测逻辑（GPU 切图 + 推理 + 全局 NMS） ====================
def run_tiled_inference(runner, img_rgb: np.ndarray, conf_thres: float):
    h, w = img_rgb.shape[:2]
    pad_h, pad_w = max(0, TILE - h), max(0, TILE - w)
    if pad_h > 0 or pad_w > 0:
        img_work = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        img_work = img_rgb
    wh, ww = img_work.shape[:2]

    xs, ys = get_grid(ww), get_grid(wh)
    offsets = [(x0, y0) for y0 in ys for x0 in xs]

    img_gpu = torch.from_numpy(img_work).to("cuda", non_blocking=True)
    img_nchw = img_gpu.permute(2, 0, 1).float().div_(255.0)
    tiles_gpu = torch.stack([img_nchw[:, y0: y0 + TILE, x0: x0 + TILE] for (x0, y0) in offsets], dim=0)

    # ★ 4060 8GB 适配 2：每次最多推 16 块切片，防爆显存
    chunks = [runner(tiles_gpu[i: i + 16]).clone() for i in range(0, len(offsets), 16)]
    preds = torch.cat(chunks, dim=0).transpose(1, 2)  # [N, 8400, 10]

    all_b, all_s, all_c = [], [], []
    for i, (x0, y0) in enumerate(offsets):
        p = preds[i]
        scores, cls_ids = p[:, 4:].max(dim=1)
        mask = scores >= conf_thres
        if not mask.any():
            continue
        p_sel, s_sel, c_sel = p[mask, :4], scores[mask], cls_ids[mask]
        cx, cy, bw, bh = p_sel[:, 0], p_sel[:, 1], p_sel[:, 2], p_sel[:, 3]
        boxes = torch.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], dim=1)

        keep = batched_nms(boxes, s_sel, c_sel, 0.5)[:100]
        boxes, s_sel, c_sel = boxes[keep], s_sel[keep], c_sel[keep]

        edge_keep = torch.ones(len(boxes), dtype=torch.bool, device=boxes.device)
        if x0 > 0:
            edge_keep &= boxes[:, 0] > EDGE
        if y0 > 0:
            edge_keep &= boxes[:, 1] > EDGE
        if x0 + TILE < ww:
            edge_keep &= boxes[:, 2] < TILE - EDGE
        if y0 + TILE < wh:
            edge_keep &= boxes[:, 3] < TILE - EDGE
        if not edge_keep.any():
            continue

        boxes = boxes[edge_keep]
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] + x0).clamp(0, w)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] + y0).clamp(0, h)
        all_b.append(boxes)
        all_s.append(s_sel[edge_keep])
        all_c.append(c_sel[edge_keep])

    if not all_b:
        return np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,), dtype=int), len(offsets)

    b, s, c = torch.cat(all_b), torch.cat(all_s), torch.cat(all_c)
    keep = batched_nms(b, s, c, 0.5)[:100]
    return b[keep].cpu().numpy(), s[keep].cpu().numpy(), c[keep].cpu().numpy(), len(offsets)


# ==================== 4. 画框与局部放大可视化 ====================
def draw_and_report(img_rgb, boxes, scores, classes, elapsed_ms, n_tiles, mode):
    vis = img_rgb.copy()
    h, w = vis.shape[:2]
    thick = max(2, int(round(min(h, w) / 400)))
    font_scale = max(0.7, min(h, w) / 1400)

    crops_gallery = []
    table_rows = []

    for idx, (box, sc, cls_id) in enumerate(zip(boxes, scores, classes), start=1):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS[int(cls_id) % len(COLORS)]
        label = f"#{idx} {NAMES[int(cls_id)]} {sc:.2f}"

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thick // 2))
        ty = max(y1 - 6, th + 6)
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 6, ty + 2), color, -1)
        cv2.putText(vis, label, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), max(1, thick // 2))

        pad = 80
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = vis[cy1:cy2, cx1:cx2]
        crops_gallery.append((crop, f"#{idx} {CN_NAMES[int(cls_id)]} ({NAMES[int(cls_id)]}) | 置信度 {sc:.2f}"))

        table_rows.append([idx, f"{CN_NAMES[int(cls_id)]} ({NAMES[int(cls_id)]})", round(float(sc), 3), f"({x1}, {y1}) - ({x2}, {y2})"])

    status = "✅ PASS（未检出缺陷，良品）" if len(boxes) == 0 else f"❌ NG（检出 {len(boxes)} 处缺陷，建议拦截）"
    fps = 1000.0 / max(elapsed_ms, 0.1)
    status = "✅ PASS（良品）" if len(boxes) == 0 else f"❌ NG（检出 {len(boxes)} 处缺陷）"
    fps = 1000.0 / max(elapsed_ms, 0.1)
    summary_md = (
        f"**{status}** &nbsp;|&nbsp; "
        f"耗时：**`{elapsed_ms:.1f} ms`（`{fps:.1f} FPS`）** &nbsp;|&nbsp; "
        f"分辨率：`{w}×{h}` &nbsp;|&nbsp; 切块数：`{n_tiles}`"
    )
    return vis, crops_gallery, summary_md, table_rows


def detect_pcb(img_rgb, mode, conf_thres):
    if img_rgb is None:
        return None, [], "请先上传一张 PCB 电路板图片，或点击下方示例图片。", []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if mode == "Exp3 滑窗 + TensorRT FP16 (推荐)":
        boxes, scores, classes, n_tiles = run_tiled_inference(trt_runner, img_rgb, conf_thres)
    elif mode == "Exp3 滑窗 + PyTorch FP32":
        boxes, scores, classes, n_tiles = run_tiled_inference(pt_tiled_runner, img_rgb, conf_thres)
    else:
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        r = base_yolo.predict(img_bgr, imgsz=640, conf=conf_thres, iou=0.5, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        n_tiles = 1

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return draw_and_report(img_rgb, boxes, scores, classes, elapsed_ms, n_tiles, mode)


# ==================== 5. 搭建紧凑单屏 Gradio 可视化网页 ====================
examples = []
if os.path.exists("datasets/full/val.txt"):
    with open("datasets/full/val.txt", "r", encoding="utf-8") as f:
        val_imgs = [l.strip() for l in f if l.strip()]
    examples = [[p] for p in val_imgs[::50][:3]]

modes = ["Exp3 滑窗 + TensorRT FP16 (推荐)", "Exp3 滑窗 + PyTorch FP32"]
if base_yolo is not None:
    modes.append("Exp1 整图缩放 640 (基线对比)")

with gr.Blocks(title="工业 PCB 表面微小缺陷实时检测系统") as demo:
    gr.Markdown("## 🔍 YOLO11n + TensorRT 工业 PCB 表面缺陷实时检测系统（RTX 4060 本地版）")

    with gr.Row():
        # 左栏：上传 + 参数 + 按钮 + 示例图（紧凑一屏）
        with gr.Column(scale=4):
            inp_img = gr.Image(type="numpy", label="上传 PCB 原图", height=240)
            inp_mode = gr.Radio(choices=modes, value=modes[0], label="推理引擎与方案")
            inp_conf = gr.Slider(0.10, 0.80, value=0.25, step=0.05, label="置信度阈值（低防漏检 / 高防误报）")
            btn = gr.Button("🚀 开始质检", variant="primary")
            if examples:
                gr.Examples(examples=examples, inputs=[inp_img], label="一键加载未见新板型测试图")

        # 右栏：单行状态栏 + 适中尺寸整图 + 标签页（放大复检 / 明细表）
        with gr.Column(scale=6):
            out_md = gr.Markdown("**等待上传图片或点击左侧示例图...**")
            out_img = gr.Image(type="numpy", label="整图检测结果（点右上角可全屏查看）", height=350)
            with gr.Tabs():
                with gr.Tab("🔍 微小缺陷局部放大复检"):
                    out_gallery = gr.Gallery(columns=5, height=180, object_fit="contain", show_label=False)
                with gr.Tab("📋 缺陷检出明细表"):
                    out_table = gr.Dataframe(
                        headers=["编号", "缺陷类别", "置信度", "像素坐标 (x1,y1)-(x2,y2)"],
                        show_label=False,
                    )

    btn.click(detect_pcb, inputs=[inp_img, inp_mode, inp_conf], outputs=[out_img, out_gallery, out_md, out_table])

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        allowed_paths=[os.path.abspath(".")],
    )
