"""Tạo các sơ đồ tổng quan tiếng Việt phục vụ báo cáo PaySim."""

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "diagrams" / "report"
NAVY = "#17324D"
BLUE = "#DCEBFA"
PALE = "#F3F7FB"
TEAL = "#DDF2EE"
GOLD = "#FFF0CC"
RED = "#FCE2E3"
INK = "#203247"
MUTED = "#52677D"
EDGE = "#54799D"
FONT = "DejaVu Sans"


def base(title, subtitle, figsize=(13, 7)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.96, title, ha="center", va="top", fontsize=21,
            fontweight="bold", color=NAVY, fontfamily=FONT)
    ax.text(0.5, 0.90, subtitle, ha="center", va="top", fontsize=11.5,
            color=MUTED, fontfamily=FONT)
    return fig, ax


def box(ax, x, y, w, h, title, body="", color=BLUE, title_size=12,
        body_size=9.5, align="center", radius=0.025):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        linewidth=1.5, edgecolor="#8EABC6", facecolor=color,
    )
    ax.add_patch(patch)
    left = x + 0.025 if align == "left" else x + w / 2
    ha = "left" if align == "left" else "center"
    if body:
        ax.text(left, y + h * 0.67, title, ha=ha, va="center",
                fontsize=title_size, fontweight="bold", color=NAVY,
                fontfamily=FONT)
        ax.text(left, y + h * 0.34, body, ha=ha, va="center",
                fontsize=body_size, color=INK, fontfamily=FONT,
                linespacing=1.35, wrap=True)
    else:
        ax.text(left, y + h / 2, title, ha=ha, va="center",
                fontsize=title_size, fontweight="bold", color=NAVY,
                fontfamily=FONT, wrap=True)
    return (x, y, w, h)


def arrow(ax, start, end, label=None, curve=0.0, color=EDGE):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": color,
                    "connectionstyle": f"arc3,rad={curve}"},
    )
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.018, label, ha="center", va="bottom",
                fontsize=8.5, color=MUTED, fontfamily=FONT,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


def save(fig, slug):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{slug}.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    fig.savefig(OUT / f"{slug}.svg", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = base(
        "Kiến trúc tổng thể hệ thống",
        "Giao diện, API và pipeline dự đoán dùng chung các artifact đã huấn luyện",
        (16, 8),
    )
    row_y, row_h, row_w = .55, .22, .14
    xs = [.025, .187, .349, .511, .673, .835]
    box(ax, xs[0], row_y, row_w, row_h, "Người dùng", "Nhập giao dịch\nhoặc tệp", GOLD, title_size=10.5, body_size=8.7)
    box(ax, xs[1], row_y, row_w, row_h, "Giao diện / API", "Streamlit\nFastAPI REST", BLUE, title_size=10, body_size=8.7)
    box(ax, xs[2], row_y, row_w, row_h, "Lớp nghiệp vụ", "Kiểm tra đầu vào\nĐiều phối xử lý", PALE, title_size=10, body_size=8.4)
    box(ax, xs[3], row_y, row_w, row_h, "Tiền xử lý", "Feature v5 · full\n14 đặc trưng + scaler", BLUE, title_size=10, body_size=8.1)
    box(ax, xs[4], row_y, row_w, row_h, "Năm mô hình", "IF · RF · XGBoost\nAutoencoder · ANN", TEAL, title_size=10, body_size=8.2)
    box(ax, xs[5], row_y, row_w, row_h, "Kết quả", "Ngưỡng riêng\nCảnh báo ≥ 3/5", GOLD, title_size=10, body_size=8.5)
    for i in range(5):
        arrow(ax, (xs[i] + row_w, row_y + row_h / 2),
              (xs[i + 1], row_y + row_h / 2))
    box(ax, .19, .19, .22, .16, "SQLite", "Lịch sử cục bộ\nStreamlit ghi dữ liệu", PALE,
        title_size=10.5, body_size=8.8)
    box(ax, .61, .19, .25, .16, "Artifact đã huấn luyện", "Năm model · scaler · ngưỡng\nmetadata · manifest", PALE,
        title_size=10.5, body_size=8.8)
    arrow(ax, (xs[1] + row_w / 2, row_y), (.30, .35), label="Ghi lịch sử")
    arrow(ax, (.735, .35), (xs[4] + row_w / 2, row_y), label="Nạp khi suy luận")
    ax.text(.5, .07,
            "API trả kết quả dự đoán; lịch sử phân tích từ giao diện được lưu cục bộ.",
            ha="center", va="center", fontsize=9, color=MUTED, fontfamily=FONT)
    save(fig, "01_kien_truc_tong_the")


def horizontal_flow(slug, title, subtitle, steps, colors=None, figsize=(14, 6)):
    fig, ax = base(title, subtitle, figsize)
    n = len(steps)
    left, right, gap = .035, .965, .018
    w = (right - left - gap * (n - 1)) / n
    y, h = .40, .28
    palette = colors or [BLUE, TEAL, PALE, GOLD, RED, BLUE]
    for i, (head, body) in enumerate(steps):
        x = left + i * (w + gap)
        box(ax, x, y, w, h, head, body, palette[i % len(palette)],
            title_size=10.2, body_size=8.5)
        if i < n - 1:
            arrow(ax, (x + w + .003, y + h / 2),
                  (x + w + gap - .003, y + h / 2))
    save(fig, slug)


def training_flow():
    horizontal_flow(
        "02_luong_huan_luyen",
        "Luồng huấn luyện và đánh giá mô hình",
        "Lần huấn luyện hiện tại: 124.760 giao dịch · chia theo thời gian · bộ đặc trưng full",
        [
            ("PaySim CSV", "6.362.620 dòng\n8.213 gian lận"),
            ("Kiểm tra & lấy mẫu", "Giữ toàn bộ gian lận\nLấy mẫu bình thường"),
            ("Chia theo thời gian", "Train 85.529\nVal 18.451 · Test 20.780"),
            ("Tạo đặc trưng", "6 trường đầu vào\n14 đặc trưng full"),
            ("Huấn luyện", "IF · RF · XGBoost\nAutoencoder · ANN"),
            ("Validation & test", "Chọn ngưỡng trên val\nĐánh giá có trọng số"),
            ("Artifact", "Model · scaler · ngưỡng\nmetric · manifest"),
        ],
        figsize=(17, 6.5),
    )


def prediction_flow():
    horizontal_flow(
        "03_luong_du_doan",
        "Luồng phân tích một giao dịch",
        "Quy trình dùng chung cho giao diện Streamlit và API FastAPI",
        [
            ("Nhận dữ liệu", "type · amount\n4 số dư trước và sau"),
            ("Kiểm tra", "Cột bắt buộc\nKiểu và giá trị"),
            ("Tiền xử lý", "log1p · one-hot\nscaler đã lưu"),
            ("Năm mô hình", "Mỗi model tạo\nđiểm số riêng"),
            ("Áp dụng ngưỡng", "Ngưỡng riêng\nđã chọn trên val"),
            ("Đồng thuận", "Đếm phiếu\nít nhất 3/5"),
            ("Trả kết quả", "Điểm · cảnh báo\nSHAP khi phù hợp"),
        ],
        figsize=(17, 6.5),
    )


def feature_flow():
    fig, ax = base(
        "Pipeline tạo đặc trưng hiện tại",
        "Chế độ full: sử dụng số dư trước và sau giao dịch; feature version 4/5 tạo 14 đặc trưng",
        (15, 7),
    )
    box(ax, .035, .59, .20, .22, "Dữ liệu đầu vào", "type · amount\noldbalanceOrg\nnewbalanceOrig\noldbalanceDest\nnewbalanceDest", BLUE, body_size=9.2)
    box(ax, .30, .59, .20, .22, "Biến đổi số", "log1p(amount / số dư)\nSai lệch số dư có dấu\nChênh lệch trước – sau", TEAL, body_size=9.3)
    box(ax, .565, .59, .18, .22, "Mã hóa loại", "5 biến one-hot:\nCASH_IN · CASH_OUT\nDEBIT · PAYMENT\nTRANSFER", GOLD, body_size=9)
    box(ax, .80, .59, .16, .22, "Đầu ra", "14 đặc trưng\nđã chuẩn hóa", RED, body_size=10)
    arrow(ax, (.235, .70), (.30, .70))
    arrow(ax, (.50, .70), (.565, .70))
    arrow(ax, (.745, .70), (.80, .70))
    box(ax, .13, .20, .30, .19, "step", "Dùng để chia dữ liệu theo thời gian\nvà tính trọng số; không đưa vào model", PALE, body_size=9)
    box(ax, .57, .20, .30, .19, "Không dùng làm đầu vào", "Mã tài khoản · isFlaggedFraud\nstep (ngoài chia thời gian/trọng số)\nisFraud (chỉ là nhãn)", PALE, body_size=9)
    ax.text(.5, .085,
            "Các số dư trước/sau được dùng để tạo đặc trưng. isFraud chỉ là nhãn huấn luyện và đánh giá.",
            ha="center", va="center", fontsize=9, color=MUTED, fontfamily=FONT)
    save(fig, "04_pipeline_dac_trung")


def consensus_flow():
    fig, ax = base(
        "Quy tắc cảnh báo đồng thuận",
        "Mỗi mô hình dùng ngưỡng riêng; hệ thống phát cảnh báo khi tổng số phiếu đạt ít nhất 3",
        (13, 8),
    )
    model_names = ["Isolation Forest", "Random Forest", "XGBoost", "Autoencoder", "ANN"]
    positions = [(.08, .62), (.37, .62), (.66, .62), (.225, .37), (.515, .37)]
    centers = []
    for (x, y), name in zip(positions, model_names):
        box(ax, x, y, .24, .14, name, "Điểm số → ngưỡng riêng → 0/1", BLUE,
            title_size=10.2, body_size=8.4)
        centers.append((x + .12, y))
    box(ax, .36, .13, .28, .14, "Bộ đếm phiếu", "Tổng số mô hình đánh dấu", GOLD,
        title_size=11, body_size=9)
    for cx, cy in centers:
        arrow(ax, (cx, cy), (.50, .27))
    box(ax, .10, .08, .20, .12, "0–2 phiếu", "Không đồng thuận", TEAL,
        title_size=10, body_size=8.6)
    box(ax, .70, .08, .20, .12, "3–5 phiếu", "Cảnh báo đồng thuận", RED,
        title_size=10, body_size=8.6)
    arrow(ax, (.36, .18), (.30, .14), label="< 3")
    arrow(ax, (.64, .18), (.70, .14), label="≥ 3")
    ax.text(.5, .035,
            "Cảnh báo dùng để ưu tiên rà soát; không phải kết luận xác nhận gian lận.",
            ha="center", va="center", fontsize=9, color=MUTED, fontfamily=FONT)
    save(fig, "05_co_che_dong_thuan")


def evaluation_flow():
    horizontal_flow(
        "06_quy_trinh_danh_gia",
        "Quy trình đánh giá tránh dùng tập test để chọn ngưỡng",
        "Tách theo thời gian; báo cáo metric có trọng số theo giai đoạn và lớp",
        [
            ("Train", "Khớp scaler\nHuấn luyện model"),
            ("Validation", "Theo dõi học\nChọn ngưỡng F1"),
            ("Model cố định", "Lưu model\nngưỡng · metadata"),
            ("Test", "Đánh giá cuối\nkhông chọn ngưỡng"),
            ("Báo cáo", "Precision · Recall\nF1 · ROC-AUC · PR-AUC"),
        ],
        figsize=(14, 6),
    )


def main():
    matplotlib.rcParams["font.family"] = FONT
    architecture()
    training_flow()
    prediction_flow()
    feature_flow()
    consensus_flow()
    evaluation_flow()
    print("Created 6 report diagrams in diagrams/report.")


if __name__ == "__main__":
    main()
