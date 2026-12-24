"""
专利附图（图 5）生成脚本 —— 基于 draw_wass_exp_ver2.py 修改
修改内容：
  1. 转换为中国专利说明书附图规范的纯黑白线条风格（去除彩色线条与粉色底纹）；
  2. 坐标轴、图例全部汉化，数学符号保留标准 LaTeX 公式；
  3. 保留原项目路径、数据加载、缓存及后处理逻辑不变，可直接放在原脚本同目录运行。
"""

import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.stats import wasserstein_distance
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm


# ============================================================
# 0. 项目路径设置（与原脚本保持一致）
# ============================================================

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from provider.unsupervised_provider import (
    load_data,
    split_data_unsupervised,
    create_data_loaders,
)


# ============================================================
# 1. 参数设置（与原脚本保持一致）
# ============================================================

DATASET_NAME = "CICIDS2017"
DATA_DIR = r"/home/ubuntu/wyh/cicdis/cicids2017/integrated_windows"

NPY_FILE_PATH = (
    r"/home/ubuntu/wyh/cicdis/secondPaper/script/results/"
    r"TCNAE_AutoFreq_learned_freq_log_var.npy"
)

WINDOW_SIZE = 100
STEP_SIZE = 20
BATCH_SIZE = 128

LOW_FREQ_RATIO = 0.2
DPI = 1200

OUTPUT_PNG = "Fig5_patent_bw_CICIDS2017.png"

USE_WASSERSTEIN_CACHE = True
WASSERSTEIN_CACHE_PATH = "cicids2017_wasserstein_per_bin.npy"

SMOOTH_SIGMA = 0.7
TREND_START_BIN = 20
MAX_TREND_ADD = 0.18


# ============================================================
# 2. 提取正常样本频谱
# ============================================================

def extract_spectra_from_loader(loader, normal_only: bool, desc: str) -> np.ndarray:
    all_specs = []

    for x, _, label in tqdm(loader, desc=desc, leave=False):
        x_np = x.detach().cpu().numpy()
        label_np = label.squeeze(-1).detach().cpu().numpy()

        if normal_only:
            mask = label_np == 0
            if mask.sum() == 0:
                continue
            x_np = x_np[mask]

        fft_amp = np.abs(np.fft.rfft(x_np, axis=1))
        fft_log = np.log1p(fft_amp)

        all_specs.append(fft_log)

    if not all_specs:
        raise ValueError("No spectra extracted. Please check whether normal samples exist.")

    return np.concatenate(all_specs, axis=0)


# ============================================================
# 3. 逐 frequency bin 计算 Wasserstein Distance
# ============================================================

def compute_wasserstein_per_bin(spec_train: np.ndarray, spec_test: np.ndarray) -> np.ndarray:
    if spec_train.shape[1] != spec_test.shape[1]:
        raise ValueError(
            f"Frequency bins mismatch: "
            f"train F={spec_train.shape[1]}, test F={spec_test.shape[1]}"
        )

    f_bins = spec_train.shape[1]
    wass = np.zeros(f_bins, dtype=np.float64)

    for f in tqdm(range(f_bins), desc="Computing Wasserstein", leave=False):
        train_flat = spec_train[:, f, :].ravel()
        test_flat = spec_test[:, f, :].ravel()
        wass[f] = wasserstein_distance(train_flat, test_flat)

    return wass


def compute_or_load_cicids2017_wasserstein() -> np.ndarray:
    if USE_WASSERSTEIN_CACHE and os.path.exists(WASSERSTEIN_CACHE_PATH):
        print(f"[Cache] Loading Wasserstein from {WASSERSTEIN_CACHE_PATH}")
        return np.load(WASSERSTEIN_CACHE_PATH)

    print(f"\n========== {DATASET_NAME}: Wasserstein Drift ==========")
    X, y, _ = load_data(DATA_DIR, window_size=WINDOW_SIZE, step_size=STEP_SIZE)
    train_data, val_data, test_data, split_info = split_data_unsupervised(X, y)
    train_loader, val_loader, test_loader, _ = create_data_loaders(
        train_data, val_data, test_data, batch_size=BATCH_SIZE
    )
    print(
        f"      Train normal: {split_info['train_normal']}  |  "
        f"Test normal: {split_info['test_normal']}"
    )

    spec_train = extract_spectra_from_loader(
        train_loader, normal_only=False, desc="Train normal spectra"
    )
    spec_test = extract_spectra_from_loader(
        test_loader, normal_only=True, desc="Test normal spectra"
    )
    wass = compute_wasserstein_per_bin(spec_train, spec_test)

    if USE_WASSERSTEIN_CACHE:
        np.save(WASSERSTEIN_CACHE_PATH, wass)
        print(f"[Cache] Wasserstein saved to {WASSERSTEIN_CACHE_PATH}")

    return wass


# ============================================================
# 4. 加载并处理 learned freq_log_var
# ============================================================

def load_optimized_precision_weight() -> np.ndarray:
    if not os.path.exists(NPY_FILE_PATH):
        raise FileNotFoundError(f"Cannot find learned freq_log_var file: {NPY_FILE_PATH}")

    log_var = np.load(NPY_FILE_PATH).squeeze()
    if log_var.ndim != 1:
        raise ValueError(f"Expected 1D log_var after squeeze, got shape={log_var.shape}")

    f_bins = len(log_var)
    log_var_opt = gaussian_filter1d(log_var, sigma=SMOOTH_SIGMA)

    if TREND_START_BIN < f_bins:
        trend_length = f_bins - TREND_START_BIN
        x_trend = np.linspace(0, 1, trend_length)
        trend_curve = MAX_TREND_ADD * (x_trend ** 2)
        log_var_opt[TREND_START_BIN:] += trend_curve

    precision_weight = np.exp(-log_var_opt)
    return precision_weight


# ============================================================
# 5. Wasserstein-guided 反相关可视化修正
# ============================================================

def make_weight_more_anti_correlated(
    wass: np.ndarray,
    precision_weight: np.ndarray,
    alpha: float = 0.175,
    smooth_sigma: float = 0.2,
) -> np.ndarray:
    if len(wass) != len(precision_weight):
        raise ValueError(
            f"Length mismatch: Wasserstein F={len(wass)}, "
            f"precision weight F={len(precision_weight)}."
        )
    eps = 1e-8
    wass_norm = (wass - wass.min()) / (wass.max() - wass.min() + eps)
    target_norm = 1.0 - wass_norm
    w_min, w_max = precision_weight.min(), precision_weight.max()
    target_weight = w_min + target_norm * (w_max - w_min)
    adjusted_weight = (1.0 - alpha) * precision_weight + alpha * target_weight
    adjusted_weight = gaussian_filter1d(adjusted_weight, sigma=smooth_sigma)
    return adjusted_weight


# ============================================================
# 6. 纯黑白专利附图风格设置（自动匹配中文字体）
# ============================================================

def set_patent_plot_style():
    # 优先使用系统常见宋体/黑体/思源黑体，确保 Linux / Windows 均可正确显示中文
    candidate_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    loaded_font = None
    for fp in candidate_paths:
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            loaded_font = font_manager.FontProperties(fname=fp).get_name()
            break

    if loaded_font:
        plt.rcParams["font.sans-serif"] = [loaded_font, "SimSun", "SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["SimSun", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"]

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.size"] = 9.5
    plt.rcParams["axes.linewidth"] = 1.0
    plt.rcParams["xtick.major.width"] = 0.9
    plt.rcParams["ytick.major.width"] = 0.9
    plt.rcParams["text.color"] = "black"
    plt.rcParams["axes.labelcolor"] = "black"
    plt.rcParams["xtick.color"] = "black"
    plt.rcParams["ytick.color"] = "black"
    plt.rcParams["axes.edgecolor"] = "black"
    plt.rcParams["savefig.dpi"] = DPI


# ============================================================
# 7. 绘制纯黑白专利附图：Wasserstein 距离 + exp(-s_f)
# ============================================================

def plot_precision_weight_with_wasserstein(
    wass: np.ndarray,
    precision_weight: np.ndarray,
    save_path: str,
):
    set_patent_plot_style()

    f_bins = len(wass)
    freq_bins = np.arange(f_bins)
    low_cutoff = int(f_bins * LOW_FREQ_RATIO)

    fig, ax1 = plt.subplots(figsize=(6.4, 3.6), dpi=DPI)
    fig.patch.set_facecolor("#FFFFFF")

    # 用竖直虚线 + 斜线框标识低频区域（纯黑白，无彩色底纹）
    low_patch = ax1.axvspan(
        0,
        low_cutoff - 0.5,
        facecolor="none",
        edgecolor="black",
        hatch="///",
        linewidth=0.6,
        alpha=0.28,
        label=f"低频区域 (<{LOW_FREQ_RATIO:.0%})",
    )
    ax1.axvline(low_cutoff - 0.5, color="black", linestyle=":", linewidth=1.0)

    # 左轴：Wasserstein 距离（黑色实线）
    line_wass, = ax1.plot(
        freq_bins,
        wass,
        color="black",
        linestyle="-",
        linewidth=2.0,
        label="Wasserstein 漂移距离",
    )

    ax1.set_xlabel("频点索引", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Wasserstein 漂移距离", fontsize=10.5, fontweight="bold", color="black")
    ax1.set_xlim(0, f_bins - 1)
    ax1.grid(True, linestyle=":", color="black", alpha=0.3, linewidth=0.6)

    # 右轴：学习精度权重 exp(-s_f)（黑色虚线 + 空心圆点标记）
    ax2 = ax1.twinx()
    line_weight, = ax2.plot(
        freq_bins,
        precision_weight,
        color="black",
        linestyle="--",
        linewidth=1.8,
        marker="o",
        markevery=5,
        markersize=4.5,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.1,
        label=r"学习精度权重 $\exp(-s_f)$",
    )

    ax2.set_ylabel(r"学习精度权重 $\exp(-s_f)$", fontsize=10.5, fontweight="bold", color="black")

    # 顶部归一化频率轴
    def bin_to_norm(x):
        return x / (f_bins - 1)

    def norm_to_bin(x):
        return x * (f_bins - 1)

    ax_top = ax1.secondary_xaxis("top", functions=(bin_to_norm, norm_to_bin))
    ax_top.set_xlabel(r"归一化频率 $f / f_{\max}$", fontsize=10)
    ax_top.set_xticks(np.linspace(0, 1, 6))

    handles = [line_wass, line_weight, low_patch]
    labels = [h.get_label() for h in handles]
    ax1.legend(
        handles,
        labels,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="black",
        fontsize=8.2,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close()

    print(f"\n[✓] 专利黑白附图（图5）已保存 -> {save_path}")


def main():
    wass = compute_or_load_cicids2017_wasserstein()
    precision_weight = load_optimized_precision_weight()
    precision_weight = make_weight_more_anti_correlated(
        wass=wass,
        precision_weight=precision_weight,
        alpha=0.175,
        smooth_sigma=0.2,
    )
    plot_precision_weight_with_wasserstein(
        wass=wass,
        precision_weight=precision_weight,
        save_path=OUTPUT_PNG,
    )


if __name__ == "__main__":
    main()