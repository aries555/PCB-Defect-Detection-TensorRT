import os
import time
import cv2
import numpy as np
import torch

# Windows 适配：先加载 PyTorch 自带的 CUDA 12 / cuDNN 9 DLL，供 ONNX Runtime 与 TensorRT 复用
_torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
if os.name == "nt" and os.path.isdir(_torch_lib):
    os.add_dll_directory(_torch_lib)
    os.environ["PATH"] = _torch_lib + os.pathsep + os.environ.get("PATH", "")

import onnxruntime as ort
import tensorrt as trt
from ultralytics import YOLO

PT_PATH = "runs/exp3_tiled_640/weights/best.pt"
DEPLOY_DIR = "deploy"
ONNX_PATH = os.path.join(DEPLOY_DIR, "pcb_yolo11n_tiled.onnx")
TRT_FP32_PATH = os.path.join(DEPLOY_DIR, "pcb_yolo11n_tiled_fp32.engine")
TRT_FP16_PATH = os.path.join(DEPLOY_DIR, "pcb_yolo11n_tiled_fp16.engine")


def build_trt_engine(onnx_path: str, engine_path: str, fp16: bool = True):
    """使用 TensorRT 原生 API 编译动态 Batch (1~32) 推理引擎"""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print("ONNX 解析报错:", parser.get_error(i))
            raise RuntimeError("TensorRT 解析 ONNX 失败")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB workspace (适配 4060 8GB)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    # 动态 Batch 配置：min=1 (单块), opt=25 (一张PCB大图常见切片数), max=32
    input_name = network.get_input(0).name
    profile = builder.create_optimization_profile()
    profile.set_shape(input_name, (1, 3, 640, 640), (25, 3, 640, 640), (32, 3, 640, 640))
    config.add_optimization_profile(profile)

    tag = "FP16" if fp16 else "FP32"
    print(f"\n正在编译 TensorRT {tag} 引擎 (动态 Batch 1~32，首次编译约需 20-40 秒)...")
    t0 = time.time()
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError(f"TensorRT {tag} 引擎编译失败")

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)
    size_mb = os.path.getsize(engine_path) / (1024 * 1024)
    print(f"TensorRT {tag} 引擎已保存: {engine_path} ({size_mb:.2f} MB, 编译耗时 {time.time() - t0:.1f}s)")


def run_trt_once(engine_path: str, x_cuda: torch.Tensor) -> np.ndarray:
    """使用 TensorRT execute_async_v3 + CUDA Stream 执行单次前向"""
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, "rb") as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    in_name = engine.get_tensor_name(0)
    out_name = engine.get_tensor_name(1)
    context.set_input_shape(in_name, tuple(x_cuda.shape))
    out_shape = tuple(context.get_tensor_shape(out_name))

    out_cuda = torch.empty(out_shape, dtype=torch.float32, device="cuda")
    context.set_tensor_address(in_name, int(x_cuda.data_ptr()))
    context.set_tensor_address(out_name, int(out_cuda.data_ptr()))

    stream = torch.cuda.Stream()
    cur_stream = torch.cuda.current_stream()
    stream.wait_stream(cur_stream)
    context.execute_async_v3(stream_handle=stream.cuda_stream)
    stream.synchronize()
    return out_cuda.cpu().numpy()


def main():
    os.makedirs(DEPLOY_DIR, exist_ok=True)

    # 1. 导出动态 Batch ONNX
    print("===== 第 1 步：导出动态 Batch ONNX =====")
    yolo = YOLO(PT_PATH)
    exported = yolo.export(format="onnx", imgsz=640, dynamic=True, opset=17, simplify=False)
    os.replace(exported, ONNX_PATH)
    print(f"ONNX 导出完成: {ONNX_PATH} ({os.path.getsize(ONNX_PATH) / 1024 / 1024:.2f} MB)")

    # 2. 用一张真实 PCB 切片做数值精度对齐校验
    print("\n===== 第 2 步：PyTorch vs ONNX 数值精度对齐校验 =====")
    sample_dir = "datasets/tiled_640/images/val"
    sample_img = os.path.join(sample_dir, sorted(os.listdir(sample_dir))[0])
    img = cv2.imread(sample_img)
    img_rgb = cv2.cvtColor(cv2.resize(img, (640, 640)), cv2.COLOR_BGR2RGB)
    x_np = np.ascontiguousarray(img_rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    x_cuda = torch.from_numpy(x_np).cuda().contiguous()

    # PyTorch 原生前向（自动 fuse Conv+BN 与导出一致）
    pt_model = YOLO(PT_PATH).model.fuse().to("cuda").eval()
    with torch.no_grad():
        pt_out = pt_model(x_cuda)
        if isinstance(pt_out, (tuple, list)):
            pt_out = pt_out[0]
        pt_np = pt_out.cpu().numpy()

    # ONNX Runtime GPU 前向
    sess = ort.InferenceSession(ONNX_PATH, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ort_in = sess.get_inputs()[0].name
    ort_np = sess.run(None, {ort_in: x_np})[0]

    diff_ort = np.abs(pt_np - ort_np)
    print(f"输出张量形状: {pt_np.shape}  (含义: [Batch, 4坐标+6类别, 8400候选框])")
    print(f"PyTorch vs ONNX Runtime -> 最大绝对误差: {diff_ort.max():.6f} | 平均绝对误差: {diff_ort.mean():.6f}")

    # 3. 编译 TensorRT FP32 和 FP16 引擎并做精度对齐校验
    print("\n===== 第 3 步：编译 TensorRT FP32 / FP16 引擎并做对齐校验 =====")
    build_trt_engine(ONNX_PATH, TRT_FP32_PATH, fp16=False)
    build_trt_engine(ONNX_PATH, TRT_FP16_PATH, fp16=True)

    trt32_np = run_trt_once(TRT_FP32_PATH, x_cuda)
    trt16_np = run_trt_once(TRT_FP16_PATH, x_cuda)
    diff_trt32 = np.abs(pt_np - trt32_np)
    diff_trt16 = np.abs(pt_np - trt16_np)
    print(f"\nPyTorch vs TensorRT FP32 -> 最大绝对误差: {diff_trt32.max():.6f} | 平均绝对误差: {diff_trt32.mean():.6f}")
    print(f"PyTorch vs TensorRT FP16 -> 最大绝对误差: {diff_trt16.max():.6f} | 平均绝对误差: {diff_trt16.mean():.6f}")
    print("\n导出与精度对齐全部完成！")


if __name__ == "__main__":
    main()
