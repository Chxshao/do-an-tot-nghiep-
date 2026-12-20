"""Tạo sơ đồ tiếng Việt mô tả quy trình của năm thuật toán PaySim."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "diagrams" / "algorithms"

# Giữ tên mô hình bằng tên quốc tế để dễ đối chiếu tài liệu; phần mô tả dùng
# tiếng Việt có dấu. DejaVu Sans được Matplotlib đóng gói và hỗ trợ tiếng Việt.
DIAGRAMS = {
    "isolation_forest": (
        "Isolation Forest",
        "Phát hiện bất thường không giám sát",
        [
            "Giao dịch bình thường trong giai đoạn huấn luyện",
            "Tạo nhiều cây bằng cách chọn ngẫu nhiên đặc trưng và điểm chia",
            "Đường cô lập trung bình càng ngắn, điểm bất thường càng cao",
            "Chọn ngưỡng điểm trên tập xác thực",
            "Đánh dấu giao dịch có điểm vượt ngưỡng đã chọn",
        ],
    ),
    "random_forest": (
        "Random Forest",
        "Phân loại có giám sát bằng tập hợp cây quyết định",
        [
            "Giao dịch huấn luyện đã có nhãn gian lận hoặc bình thường",
            "Lấy mẫu có hoàn lại để tạo dữ liệu riêng cho từng cây",
            "Mỗi nút chia xét một tập con đặc trưng được chọn ngẫu nhiên",
            "Gộp dự đoán của các cây thành điểm gian lận",
            "Áp dụng ngưỡng được chọn trên tập xác thực",
        ],
    ),
    "xgboost": (
        "XGBoost",
        "Phân loại có giám sát bằng cây tăng cường độ dốc",
        [
            "Giao dịch có nhãn; tăng trọng số cho lớp gian lận",
            "Tạo dự đoán ban đầu làm mốc",
            "Thêm lần lượt các cây để giảm sai số của những cây trước",
            "Dừng sớm khi diện tích dưới đường chính xác – độ bao phủ trên tập xác thực không còn cải thiện",
            "Chọn ngưỡng điểm dựa trên tập xác thực",
            "Đánh dấu giao dịch có điểm cao hơn ngưỡng đã chọn",
        ],
    ),
    "autoencoder": (
        "Autoencoder",
        "Phát hiện bất thường bằng sai số tái tạo",
        [
            "Chỉ dùng giao dịch bình thường trong giai đoạn huấn luyện",
            "Bộ mã hóa nén đặc trưng: n → 32 → 16 → 8",
            "Bộ giải mã khôi phục đặc trưng: 8 → 16 → 32 → n",
            "Sai số tái tạo càng lớn, giao dịch càng bất thường",
            "So sánh sai số với ngưỡng chọn trên tập xác thực",
        ],
    ),
    "ann": (
        "Mạng nơ-ron nhân tạo (ANN)",
        "Phân loại giao dịch có giám sát bằng mạng nơ-ron",
        [
            "Chuẩn hóa các đặc trưng giao dịch đã có nhãn",
            "Lớp dày 64 nút → hàm ReLU → Dropout 0,2",
            "Lớp dày 32 nút → ReLU → Dropout 0,2 → điểm Sigmoid",
            "Huấn luyện bằng hàm mất mát nhị phân có trọng số lớp",
            "Áp dụng ngưỡng được chọn trên tập xác thực",
        ],
    ),
}


def draw_diagram(title, subtitle, steps, destination):
    fig, ax = plt.subplots(figsize=(10, 1.38 * len(steps) + 1.2))
    fig.patch.set_facecolor("#f5f7fb")
    ax.set_facecolor("#f5f7fb")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(steps) + 0.5)
    ax.axis("off")
    ax.text(
        0.5,
        len(steps) + 0.25,
        title,
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color="#15253c",
        fontfamily="DejaVu Sans",
    )
    ax.text(
        0.5,
        len(steps) - 0.1,
        subtitle,
        ha="center",
        va="center",
        fontsize=11,
        color="#5b6b82",
        fontfamily="DejaVu Sans",
    )

    top = len(steps) - 0.85
    for index, label in enumerate(steps):
        y = top - index
        box = FancyBboxPatch(
            (0.07, y - 0.30),
            0.86,
            0.60,
            boxstyle="round,pad=0.018,rounding_size=0.06",
            linewidth=1.2,
            edgecolor="#aac3e8",
            facecolor="#ffffff" if index % 2 == 0 else "#eaf2ff",
        )
        ax.add_patch(box)
        ax.text(
            0.5,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
            color="#20334e",
            wrap=True,
            fontfamily="DejaVu Sans",
        )
        if index < len(steps) - 1:
            ax.annotate(
                "",
                xy=(0.5, y - 0.69),
                xytext=(0.5, y - 0.36),
                arrowprops={"arrowstyle": "-|>", "lw": 1.4, "color": "#597da9"},
            )

    fig.tight_layout(pad=1.2)
    fig.savefig(destination, dpi=190, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for slug, (title, subtitle, steps) in DIAGRAMS.items():
        destination = OUTPUT_DIR / f"{slug}.png"
        draw_diagram(title, subtitle, steps, destination)
        print(f"Đã tạo sơ đồ: {destination.name}")


if __name__ == "__main__":
    main()
