"""Tạo các sơ đồ chi tiết bổ sung cho phần phương pháp và thiết kế hệ thống."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from make_report_diagrams import (
    BLUE,
    GOLD,
    PALE,
    RED,
    TEAL,
    arrow,
    base,
    box,
    save,
)


def feature_modes() -> None:
    fig, ax = base(
        "So sánh bộ đặc trưng pre và full",
        "Cùng phiên bản tiền xử lý, khác nhau về thời điểm có thể biết thông tin đầu vào",
        (15, 8),
    )
    box(ax, .035, .54, .20, .21, "Thông tin giao dịch chung", "type · amount\noldbalanceOrg\noldbalanceDest", GOLD, body_size=10)
    box(ax, .34, .59, .23, .20, "Chế độ pre", "4 trường đầu vào\nMã hóa loại + log1p\n8 đặc trưng", BLUE, body_size=10)
    box(ax, .34, .29, .23, .20, "Chế độ full", "6 trường đầu vào\nThêm số dư sau giao dịch\n14 đặc trưng", TEAL, body_size=10)
    box(ax, .72, .59, .23, .20, "Artifact pre", "Model + scaler riêng\nDùng thông tin trước giao dịch", PALE, body_size=10)
    box(ax, .72, .29, .23, .20, "Artifact full", "Model + scaler riêng\nCó thông tin số dư sau giao dịch", PALE, body_size=10)
    arrow(ax, (.235, .66), (.34, .69))
    arrow(ax, (.235, .63), (.34, .39))
    arrow(ax, (.57, .69), (.72, .69))
    arrow(ax, (.57, .39), (.72, .39))
    box(ax, .18, .10, .64, .13, "Lưu ý về phạm vi dự đoán", "Chế độ full chỉ phù hợp khi số dư sau giao dịch đã có; không diễn giải như dự báo trước khi giao dịch hoàn tất.", RED, title_size=10.5, body_size=9)
    save(fig, "07_so_sanh_che_do_pre_full")


def model_families() -> None:
    fig, ax = base(
        "Nhóm phương pháp và đầu ra của năm mô hình",
        "Hai cách học khác nhau, cùng được chuyển thành quyết định bằng ngưỡng riêng trên validation",
        (15, 8),
    )
    box(ax, .04, .54, .20, .20, "Dữ liệu giao dịch", "Đặc trưng pre hoặc full\nNhãn isFraud khi có giám sát", GOLD, body_size=9.5)
    box(ax, .34, .59, .24, .20, "Phân loại có giám sát", "Random Forest\nXGBoost\nANN\nHọc từ nhãn gian lận", BLUE, body_size=10)
    box(ax, .34, .27, .24, .22, "Phát hiện bất thường", "Isolation Forest\nAutoencoder\nHọc cấu trúc giao dịch bình thường", TEAL, body_size=10)
    box(ax, .70, .59, .24, .20, "Điểm phân loại", "Điểm đầu ra\nSo sánh ngưỡng riêng\nTạo nhãn 0 hoặc 1", PALE, body_size=9.5)
    box(ax, .70, .27, .24, .22, "Điểm bất thường", "Độ cô lập hoặc sai số tái tạo\nSo sánh ngưỡng riêng\nTạo nhãn 0 hoặc 1", PALE, body_size=9.5)
    arrow(ax, (.24, .65), (.34, .69))
    arrow(ax, (.24, .62), (.34, .38))
    arrow(ax, (.58, .69), (.70, .69))
    arrow(ax, (.58, .38), (.70, .38))
    box(ax, .28, .06, .44, .12, "Đầu ra của mỗi mô hình", "Điểm số không đồng nghĩa xác suất đã hiệu chuẩn.", GOLD, title_size=10, body_size=8.8)
    arrow(ax, (.82, .59), (.66, .18))
    arrow(ax, (.82, .27), (.66, .18))
    save(fig, "08_nhom_phuong_phap_mo_hinh")


def application_request_flow() -> None:
    fig, ax = base(
        "Luồng xử lý yêu cầu trên ứng dụng và API",
        "Streamlit và FastAPI chọn cùng bộ artifact theo chế độ đặc trưng đã yêu cầu",
        (16, 8),
    )
    box(ax, .035, .61, .20, .17, "Streamlit", "Nhập giao dịch\nTải CSV/XLSX theo lô", GOLD, body_size=9.5)
    box(ax, .035, .32, .20, .17, "FastAPI", "POST /api/predict\nPOST /api/predict-all", GOLD, body_size=9.5)
    box(ax, .31, .50, .20, .20, "Kiểm tra yêu cầu", "Chế độ pre/full\nTrường bắt buộc\nKiểu và giá trị", BLUE, body_size=9.5)
    box(ax, .58, .50, .18, .20, "Chọn bundle", "Artifact phù hợp\nPipeline và scaler\ntương ứng", TEAL, body_size=9.5)
    box(ax, .82, .50, .15, .20, "Dự đoán", "5 mô hình\nNgưỡng riêng", PALE, body_size=9.5)
    arrow(ax, (.235, .70), (.31, .63))
    arrow(ax, (.235, .40), (.31, .56))
    arrow(ax, (.51, .60), (.58, .60))
    arrow(ax, (.76, .60), (.82, .60))
    box(ax, .56, .10, .36, .17, "Kết quả trả về", "Điểm số · nhãn model · cảnh báo đồng thuận", RED, body_size=8.8)
    box(ax, .07, .10, .34, .17, "Lịch sử cục bộ", "Streamlit ghi kết quả phân tích vào SQLite", PALE, body_size=8.8)
    arrow(ax, (.895, .50), (.76, .27))
    arrow(ax, (.56, .18), (.41, .18), label="Ghi lịch sử từ giao diện")
    save(fig, "09_luong_yeu_cau_streamlit_api")


def threshold_selection() -> None:
    fig, ax = base(
        "Quy trình chọn ngưỡng và đánh giá cuối",
        "Không sử dụng tập test để chọn ngưỡng hoặc lựa chọn mô hình được đề xuất",
        (15, 7),
    )
    box(ax, .035, .55, .19, .24, "Tập train", "Khớp scaler\nHuấn luyện model\nDùng trọng số lớp khi phù hợp", BLUE, body_size=9.3)
    box(ax, .28, .55, .19, .24, "Tập validation", "Tính điểm từng model\nChọn ngưỡng theo F1\nSo sánh PR-AUC", TEAL, body_size=9.3)
    box(ax, .525, .55, .19, .24, "Cố định cấu hình", "Lưu model, scaler\nNgưỡng và metadata\nChọn model theo validation", GOLD, body_size=9.3)
    box(ax, .77, .55, .19, .24, "Tập test", "Áp dụng cấu hình đã chốt\nTính metric cuối\nKhông điều chỉnh ngưỡng", RED, body_size=9.3)
    for a, b in [((.225, .67), (.28, .67)), ((.47, .67), (.525, .67)), ((.715, .67), (.77, .67))]:
        arrow(ax, a, b)
    box(ax, .18, .18, .64, .17, "Báo cáo kết quả", "Precision · Recall · F1-score · ROC-AUC · PR-AUC có trọng số; ma trận nhầm lẫn trình bày số mẫu quan sát.", PALE, title_size=10.5, body_size=9)
    arrow(ax, (.865, .55), (.70, .35))
    ax.text(.5, .08, "Trọng số theo giai đoạn thời gian và lớp giúp điều chỉnh ảnh hưởng của việc lấy mẫu giao dịch bình thường.", ha="center", va="center", fontsize=9, color="#52677D")
    save(fig, "10_chon_nguong_va_danh_gia")


def shap_review_flow() -> None:
    fig, ax = base(
        "Vai trò của SHAP trong giải thích kết quả",
        "SHAP giải thích đóng góp của đặc trưng vào điểm mô hình cây; người dùng vẫn cần rà soát giao dịch",
        (14, 7.5),
    )
    box(ax, .04, .58, .20, .20, "Giao dịch đầu vào", "Dữ liệu theo chế độ\npre hoặc full", GOLD, body_size=9.5)
    box(ax, .33, .58, .25, .20, "Mô hình cây được chọn", "Random Forest hoặc XGBoost\nTheo PR-AUC validation\ntrong bundle hiện tại", BLUE, body_size=9.3)
    box(ax, .68, .58, .27, .20, "Giải thích SHAP", "Đóng góp từng đặc trưng\nđẩy điểm lên hoặc xuống\nso với giá trị cơ sở", TEAL, body_size=9.3)
    arrow(ax, (.24, .68), (.33, .68))
    arrow(ax, (.58, .68), (.68, .68))
    box(ax, .10, .19, .30, .18, "Người dùng xem kết quả", "Điểm mô hình, ngưỡng và các đặc trưng đóng góp", PALE, body_size=9)
    box(ax, .55, .19, .38, .18, "Rà soát nghiệp vụ", "SHAP không xác nhận gian lận.\nĐối chiếu thông tin và quy trình\nkiểm tra nghiệp vụ.", RED, body_size=8.2)
    arrow(ax, (.81, .58), (.70, .37))
    arrow(ax, (.40, .28), (.55, .28), label="Đánh giá thêm")
    save(fig, "11_quy_trinh_giai_thich_shap")


def main() -> None:
    feature_modes()
    model_families()
    application_request_flow()
    threshold_selection()
    shap_review_flow()
    print("Đã tạo thêm 5 sơ đồ báo cáo (PNG và SVG).")


if __name__ == "__main__":
    main()
