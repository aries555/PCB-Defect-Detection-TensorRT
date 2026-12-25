import os
import numpy as np

MAT_PATH = "BDGP.mat"


def summarize_array(name, arr, depth=0, max_items=5):
    indent = "  " * depth
    if isinstance(arr, dict):
        print(f"{indent}{name}: dict, keys={list(arr.keys())}")
        for k, v in arr.items():
            summarize_array(k, v, depth + 1, max_items)
    elif isinstance(arr, (list, tuple)):
        print(f"{indent}{name}: {type(arr).__name__}, len={len(arr)}")
        for i, v in enumerate(arr[:min(len(arr), max_items)]):
            summarize_array(f"[{i}]", v, depth + 1, max_items)
    elif isinstance(arr, np.ndarray):
        print(f"{indent}{name}: ndarray, shape={arr.shape}, dtype={arr.dtype}")
        if arr.dtype == object:
            print(f"{indent}  object array, size={arr.size}")
            flat = arr.ravel()
            for i in range(min(len(flat), max_items)):
                summarize_array(f"[flat {i}]", flat[i], depth + 1, max_items)
        elif arr.dtype.names is not None:
            print(f"{indent}  structured fields={arr.dtype.names}")
            flat = arr.ravel()
            for i in range(min(len(flat), max_items)):
                print(f"{indent}  item[{i}]:")
                for fn in arr.dtype.names:
                    summarize_array(fn, flat[i][fn], depth + 2, max_items)
        elif arr.size <= 10:
            print(f"{indent}  values={arr.tolist()}")
        else:
            if np.issubdtype(arr.dtype, np.number):
                try:
                    print(
                        f"{indent}  min={np.nanmin(arr):.6g}, "
                        f"max={np.nanmax(arr):.6g}, "
                        f"sample={arr.ravel()[:5].tolist()}"
                    )
                except Exception as e:
                    print(f"{indent}  (min/max failed: {e})")
            elif arr.dtype.kind in ("U", "S"):
                print(f"{indent}  sample strings={arr.ravel()[:3].tolist()}")
            else:
                print(f"{indent}  sample={arr.ravel()[:5]}")
    else:
        s = repr(arr)
        if len(s) > 120:
            s = s[:120] + "..."
        print(f"{indent}{name}: {type(arr).__name__} = {s}")


def inspect_with_scipy(path):
    from scipy.io import loadmat, whosmat

    print("=== whosmat (只列变量元信息) ===")
    try:
        info = whosmat(path)
        for item in info:
            # (name, shape, class)
            print(item)
    except Exception as e:
        print("whosmat failed:", repr(e))
        return False

    print("\n=== loadmat 详细信息 ===")
    data = None
    try:
        # simplify_cells=True 能把 MATLAB 的 cell/struct 展成 Python list/dict，更好读
        data = loadmat(path, simplify_cells=True)
    except Exception as e:
        print("loadmat(simplify_cells=True) failed:", repr(e))
        try:
            data = loadmat(path)
        except Exception as e2:
            print("loadmat default failed:", repr(e2))
            return False

    for k, v in data.items():
        if k.startswith("__"):
            continue
        summarize_array(k, v)
    return True


def inspect_with_h5py(path):
    import h5py

    print("\n=== HDF5 / MATLAB v7.3 检测 ===")
    with h5py.File(path, "r") as f:
        def visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(f"Dataset: {name}, shape={obj.shape}, dtype={obj.dtype}")
                try:
                    if obj.size <= 10:
                        print("  values:", obj[()])
                    else:
                        sample = obj[()].ravel()[:5]
                        print("  sample:", sample)
                except Exception as e:
                    print("  (read sample failed:", repr(e), ")")
            else:
                print(f"Group: {name}")

        f.visititems(visitor)


def main():
    if not os.path.exists(MAT_PATH):
        print(f"找不到文件: {MAT_PATH}")
        return

    size_mb = os.path.getsize(MAT_PATH) / 1024 / 1024
    print(f"文件: {MAT_PATH}, 大小: {size_mb:.2f} MB\n")

    ok = inspect_with_scipy(MAT_PATH)
    if not ok:
        try:
            inspect_with_h5py(MAT_PATH)
        except Exception as e:
            print("h5py 检测也失败:", repr(e))


if __name__ == "__main__":
    main()