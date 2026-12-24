"""统计清洗前的原始流数量，以及按 provider 规则划分后的窗口数。

在 main() 开头设置路径和比例后，直接运行本文件即可，无需命令行参数。
默认路径相对于脚本所在的项目目录定位，适用于 Linux 和 Windows。
默认使用当前主训练入口的 6:1:3 划分；将 val_ratio 改为 0.2 可使用
provider_6_1_3.split_data_chronologically 的默认 6:2:2 划分。
只读取窗口数组的形状，不标准化数据、不训练模型、不修改数据文件。
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import CICIDS_WINDOW_SIZE, CICIDS_WINDOW_STEP


def load_window_shapes(data_dir, window_size, step_size):
    """与 provider.load_data 使用相同文件名，以只读内存映射读取形状。"""
    suffix = f"w{window_size}_s{step_size}.npy"
    X = np.load(data_dir / f"selected_X_{suffix}", mmap_mode="r", allow_pickle=False)
    y = np.load(data_dir / f"selected_y_{suffix}", mmap_mode="r", allow_pickle=False)

    if X.ndim != 3 or X.shape[1] != window_size:
        raise ValueError(f"特征数组应为 [窗口数, {window_size}, 特征数]，实际为 {X.shape}")
    if y.shape != X.shape[:2]:
        raise ValueError(f"标签数组应为 {X.shape[:2]}，实际为 {y.shape}")
    return X.shape, y.shape


def split_window_counts(total_windows, train_ratio, val_ratio):
    """严格沿用 provider 的两个切分点，包括 int() 的取整位置。"""
    if not (0 <= train_ratio <= 1 and 0 <= val_ratio <= 1
            and train_ratio + val_ratio <= 1):
        raise ValueError("训练集、验证集比例必须在 [0, 1] 内，且两者之和不能超过 1")

    train_end = int(total_windows * train_ratio)
    val_end = int(total_windows * (train_ratio + val_ratio))
    return train_end, val_end - train_end, total_windows - val_end


def is_data_row(row):
    """跳过空行及仅含空白的行，保留含空字段的原始记录。"""
    return bool(row) and (len(row) != 1 or bool(row[0].strip()))


def count_csv_flows(csv_path):
    """逐条统计 CSV 记录，排除表头；正确处理引号中的换行。"""
    # 清洗脚本使用 latin 编码；这里使用对应的 latin-1。
    with csv_path.open("r", encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next((row for row in reader if is_data_row(row)), None)
        if header is None:
            raise ValueError(f"原始 CSV 为空，没有表头：{csv_path}")
        return sum(1 for row in reader if is_data_row(row))


def count_raw_flows(raw_dir):
    """只统计 original 目录本层的 CSV，不重复统计清洗/聚合副本。"""
    csv_files = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".csv"
    )
    if not csv_files:
        raise FileNotFoundError(f"没有找到原始 CSV，请通过 --raw-dir 指定目录：{raw_dir}")

    print("\n正在逐文件统计原始 CSV：", flush=True)
    total_flows = 0
    for path in csv_files:
        count = count_csv_flows(path)
        total_flows += count
        print(f"  {path.name}: {count:,} 条流", flush=True)
    return total_flows


def main(argv=None):
    # ==================== 一键运行配置 ====================
    # 本脚本放在项目的 dataprovider 目录，路径自动跟随服务器上的项目位置。
    data_dir = PROJECT_ROOT / "cicids2017" / "selected_features"
    raw_dir = PROJECT_ROOT / "cicids2017" / "original"

    # 如果服务器的数据不在项目目录内，直接改成实际 Linux 绝对路径，例如：
    # data_dir = Path("/data/cicids2017/selected_features")
    # raw_dir = Path("/data/cicids2017/original")
    window_size = CICIDS_WINDOW_SIZE
    step_size = CICIDS_WINDOW_STEP
    train_ratio = 0.6
    val_ratio = 0.1  # 当前训练入口为 6:1:3；改为 0.2 则是 6:2:2。
    # ======================================================

    # 命令行参数仅用于兼容之前的用法；直接调用 main() 使用上面的配置。
    parser = argparse.ArgumentParser(
        description="统计原始 CSV 流数量和训练/验证/测试窗口数，可直接运行。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path,
                        default=data_dir,
                        help="provider 读取的 selected_X/selected_y 所在目录")
    parser.add_argument("--raw-dir", type=Path,
                        default=raw_dir,
                        help="清洗前的原始 CSV 所在目录")
    parser.add_argument("--window-size", type=int, default=window_size,
                        help="窗口大小，与生成数据时保持一致")
    parser.add_argument("--step-size", type=int, default=step_size,
                        help="滑动步长，与生成数据时保持一致")
    parser.add_argument("--train-ratio", type=float, default=train_ratio,
                        help="训练集比例，与当前主训练入口一致")
    parser.add_argument("--val-ratio", type=float, default=val_ratio,
                        help="验证集比例；provider 函数本身的默认值为 0.2")
    args = parser.parse_args(argv)

    try:
        if args.window_size <= 0 or args.step_size <= 0:
            raise ValueError("窗口大小和滑动步长必须为正整数")
        X_shape, y_shape = load_window_shapes(
            args.data_dir, args.window_size, args.step_size
        )
        total_windows = X_shape[0]
        train_count, val_count, test_count = split_window_counts(
            total_windows, args.train_ratio, args.val_ratio
        )

        print(f"窗口数据目录：{args.data_dir.resolve()}")
        print(f"原始 CSV 目录：{args.raw_dir.resolve()}")
        print(f"数组形状：X{X_shape}，y{y_shape}")
        print(f"窗口大小：{args.window_size}；滑动步长：{args.step_size}")
        print("划分比例（训练/验证/测试）："
              f"{args.train_ratio:.2%} / {args.val_ratio:.2%} / "
              f"{1 - args.train_ratio - args.val_ratio:.2%}")

        print("\n========== 窗口数统计 ==========", flush=True)
        print(f"总窗口数：      {total_windows:,}")
        print(f"训练集窗口数：  {train_count:,}")
        print(f"验证集窗口数：  {val_count:,}")
        print(f"测试集窗口数：  {test_count:,}")

        raw_flows = count_raw_flows(args.raw_dir)
        print("\n========== 原始流数统计 ==========")
        print(f"原始流数量（清洗前）：{raw_flows:,}")
        print("口径：原始 CSV 的数据记录数，不含表头和空行，包含清洗前的重复/无效记录。")
        print("窗口可能重叠，原始流数量不能用“窗口数 × 窗口大小”计算。")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"统计失败：{exc}\n")


if __name__ == "__main__":
    # 不传参数即可一键执行；同时保留可选的命令行覆盖方式。
    main()
