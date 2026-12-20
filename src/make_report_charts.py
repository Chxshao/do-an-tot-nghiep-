"""Tạo biểu đồ tiếng Việt, độ phân giải cao cho báo cáo đồ án."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagrams" / "report" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
COLORS = {"pre": "#2673A8", "full": "#E07A35", "normal": "#6C9BCF", "fraud": "#D9534F"}
MODE_LABELS = {"pre": "Pre – thông tin trước giao dịch", "full": "Full – có thêm số dư sau giao dịch"}
MODEL_ORDER = ["Random Forest", "XGBoost", "ANN", "Autoencoder", "Isolation Forest"]
METRICS = {"Precision": "precision", "Recall": "recall", "F1-score": "f1_score", "ROC-AUC": "auc_roc", "PR-AUC": "auc_pr"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 13, "axes.labelsize": 10, "font.size": 10, "figure.dpi": 150})


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def read_manifest(mode: str) -> dict:
    path = ROOT / "models" / ("pre" if mode == "pre" else "") / "training_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def distribution_chart() -> None:
    manifest = read_manifest("full")
    source = manifest["dataset"]["source_labels"]
    sample = manifest["dataset"]["labels"]
    labels = ["Bình thường", "Gian lận"]
    source_values = [source["normal"], source["fraud"]]
    sample_values = [sample["normal"], sample["fraud"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, values, title in zip(axes, [source_values, sample_values], ["Dữ liệu PaySim nguồn", "Mẫu dùng huấn luyện"]):
        bars = ax.bar(labels, values, color=[COLORS["normal"], COLORS["fraud"]], width=.58)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("Số giao dịch (thang logarit)")
        ax.grid(axis="y", alpha=.22)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value*1.12, f"{value:,}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Phân bố lớp trước và sau khi lấy mẫu", fontsize=15, fontweight="bold")
    fig.text(.5, .01, "Mẫu giữ lại toàn bộ giao dịch gian lận và lấy mẫu giao dịch bình thường; trục tung dùng thang logarit.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .92))
    save(fig, "01_phan_bo_lop_du_lieu")


def split_chart() -> None:
    manifest = read_manifest("full")
    splits = manifest["splits"]
    names = ["Huấn luyện", "Xác thực", "Kiểm tra"]
    keys = ["train", "validation", "test"]
    normal = [splits[k]["normal"] for k in keys]
    fraud = [splits[k]["fraud"] for k in keys]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    bars1 = ax.bar(names, normal, label="Bình thường", color=COLORS["normal"])
    bars2 = ax.bar(names, fraud, bottom=normal, label="Gian lận", color=COLORS["fraud"])
    ax.set_ylabel("Số giao dịch trong mẫu")
    ax.set_title("Số lượng giao dịch theo tập dữ liệu", fontweight="bold")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    for i, (n, f) in enumerate(zip(normal, fraud)):
        ax.text(i, n/2, f"{n:,}", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        ax.text(i, n+f+max(normal)*.012, f"Tổng: {n+f:,}\nGian lận: {f:,}", ha="center", va="bottom", fontsize=9)
    fig.text(.5, .01, "Các tập được chia theo thời gian mô phỏng; số liệu là số dòng quan sát trong mẫu.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, "02_chia_tap_theo_thoi_gian")


def metrics_chart() -> None:
    datasets = {mode: pd.read_csv(ROOT / "models" / ("pre" if mode == "pre" else "") / "metrics.csv").set_index("model") for mode in ("pre", "full")}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.1), sharey=True)
    x = np.arange(len(MODEL_ORDER)); width = .34
    for ax, metric_name, column in zip(axes, ["F1-score", "PR-AUC"], ["f1_score", "auc_pr"]):
        for offset, mode in zip([-width/2, width/2], ["pre", "full"]):
            vals = [float(datasets[mode].loc[m, column]) for m in MODEL_ORDER]
            bars = ax.bar(x+offset, vals, width, label=MODE_LABELS[mode], color=COLORS[mode])
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(metric_name, fontweight="bold")
        ax.set_xticks(x, ["RF", "XGBoost", "ANN", "Autoencoder", "Isolation\nForest"])
        ax.set_ylim(0, 1.16)
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("Giá trị metric có trọng số")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", bbox_to_anchor=(.5, .085), ncols=2, fontsize=9)
    fig.suptitle("So sánh kết quả mô hình theo chế độ đặc trưng", fontsize=15, fontweight="bold")
    fig.text(.5, .01, "Ngưỡng từng mô hình được chọn trên validation; metric tính trên test có trọng số theo thời gian và lớp. Hai chế độ dùng lượng thông tin đầu vào khác nhau.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .16, 1, .92))
    save(fig, "03_so_sanh_metric_pre_full")


def consensus_chart() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7))
    for ax, mode in zip(axes, ["pre", "full"]):
        directory = ROOT / "models" / ("pre" if mode == "pre" else "")
        payload = json.loads((directory / "consensus_metrics.json").read_text(encoding="utf-8"))
        cm = payload["test"]
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], ["Bình thường", "Gian lận"])
        ax.set_yticks([0, 1], ["Bình thường", "Gian lận"])
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Nhãn thực tế")
        ax.set_title(f"{MODE_LABELS[mode]}\nP={cm['precision']:.3f} | R={cm['recall']:.3f} | F1={cm['f1_score']:.3f}", fontsize=10)
        threshold = matrix.max() / 2
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center", color="white" if value > threshold else "#17324D", fontsize=12, fontweight="bold")
    fig.suptitle("Ma trận nhầm lẫn của cảnh báo đồng thuận trên tập kiểm tra", fontsize=14, fontweight="bold")
    fig.text(.5, .01, "Cảnh báo được tạo khi ít nhất 3/5 mô hình đánh dấu giao dịch. Ma trận thể hiện số mẫu thực tế, không phải số đếm có trọng số.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .06, 1, .88))
    save(fig, "04_ma_tran_nham_lan_dong_thuan")


if __name__ == "__main__":
    distribution_chart()
    split_chart()
    metrics_chart()
    consensus_chart()
    print(f"Đã lưu 4 biểu đồ PNG và SVG tại: {OUT}")
