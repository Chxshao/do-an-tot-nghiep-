"""Việt hóa và đồng bộ năm notebook minh họa project."""

from __future__ import annotations

import json
import re
from pathlib import Path


NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
MODEL_NOTEBOOKS = {
    "01_preprocessing_isolation_forest.ipynb": "Isolation Forest",
    "04_xgboost_fraud.ipynb": "XGBoost",
    "05_random_forest_fraud.ipynb": "Random Forest",
}


def markdown_for(name: str, model: str) -> list[str]:
    if name in MODEL_NOTEBOOKS:
        return [
            f"# Đánh giá mô hình {model}\n\n"
            "Notebook tải artifact đã huấn luyện của project, dựng lại mẫu PaySim và tập kiểm tra theo manifest, "
            "sau đó trình bày metric và biểu đồ. Notebook không huấn luyện lại hoặc ghi đè model.\n\n"
            "Trong ô cấu hình đầu tiên, đặt `FEATURE_SET = \"full\"` hoặc `FEATURE_SET = \"pre\"` để chọn bộ artifact tương ứng. "
            "Chế độ `pre` chỉ dùng thông tin trước giao dịch; `full` bổ sung số dư sau giao dịch. "
            "Kết quả được đối chiếu với `metrics.csv` đi kèm artifact. Việc đọc nhãn PaySim theo từng phần có thể mất vài phút.",
            "## Dựng lại mẫu và cách chia dữ liệu\n\n"
            "Notebook dùng lại hàm lấy mẫu và chia theo thời gian của pipeline huấn luyện. Trọng số đánh giá được tính theo "
            "giai đoạn thời gian và lớp để bù cho việc lấy mẫu giao dịch bình thường. Tập kiểm tra chỉ dùng cho đánh giá cuối cùng; "
            "ngưỡng được đọc từ metadata đã lưu.",
            f"## Kết quả và biểu đồ: {model}\n\n"
            "Điểm số được tính qua artifact và pipeline đặc trưng tương ứng. Biểu đồ gồm đường ROC, đường Precision–Recall, "
            "ma trận nhầm lẫn theo số mẫu, phân bố điểm và lựa chọn ngưỡng trên tập xác thực. Với Isolation Forest, điểm được "
            "đổi chiều để điểm cao hơn biểu thị mức bất thường cao hơn. Điểm số không mặc nhiên là xác suất gian lận.",
            "## Kiểm tra thông tin artifact\n\n"
            "Đối chiếu phiên bản đặc trưng, số lượng đặc trưng, ngưỡng và kiểu điểm số đã lưu. "
            "Các thông tin này cần khớp với chế độ artifact đã chọn.",
        ]

    detail = (
        "ANN là mạng nơ-ron phân loại; đầu ra sigmoid là điểm phân loại, không mặc nhiên là xác suất đã hiệu chuẩn."
        if model == "ANN"
        else "Autoencoder được huấn luyện trên giao dịch bình thường; sai số tái tạo là điểm bất thường, không phải xác suất gian lận."
    )
    return [
        f"# Đánh giá mô hình {model}\n\n"
        f"Notebook tập trung vào mô hình **{model}** trong project. Notebook tải artifact có sẵn, dựng lại dữ liệu đánh giá theo manifest "
        "và tạo biểu đồ; không huấn luyện lại hoặc thay đổi artifact.\n\n"
        "Chọn `FEATURE_SET = \"full\"` hoặc `FEATURE_SET = \"pre\"` trong ô cấu hình để chuyển giữa hai bộ artifact. "
        "Chế độ `pre` dùng thông tin có trước giao dịch; chế độ `full` có thêm số dư sau giao dịch. "
        "Kết quả được đối chiếu với metric đã lưu cùng artifact. Đọc nhãn PaySim theo từng phần có thể mất vài phút.",
        "## Dựng lại mẫu và tập kiểm tra\n\n"
        "Notebook sử dụng lại cách lấy mẫu, chia theo thời gian và tính trọng số của pipeline project. Tập xác thực dùng để theo dõi "
        "quá trình chọn ngưỡng; tập kiểm tra được giữ riêng cho đánh giá cuối cùng. Trọng số theo thời gian và lớp giúp điều chỉnh "
        "metric trước việc lấy mẫu giao dịch bình thường.",
        f"## Nạp và đánh giá artifact {model}\n\n{detail} Ngưỡng được đọc từ metadata artifact, không được chọn lại trên tập kiểm tra.",
        "## Biểu đồ đánh giá trên tập kiểm tra\n\n"
        "Đường ROC và Precision–Recall được tính có trọng số theo phân bố lớp nguồn. Ma trận nhầm lẫn thể hiện số mẫu quan sát trực tiếp. "
        "Điểm đánh dấu trên hai đường cong biểu diễn kết quả tại ngưỡng đã lưu. Các biểu đồ mô tả kết quả trên PaySim mô phỏng, "
        "không phải bằng chứng hiệu quả trên giao dịch thực tế.",
    ]


REPLACEMENTS = {
    "Artifact feature version khong khop source hien tai.": "Phiên bản đặc trưng của artifact không khớp mã nguồn hiện tại.",
    "Khong tim thay PaySim CSV:": "Không tìm thấy tệp CSV PaySim:",
    "Du lieu nguon:": "Dữ liệu nguồn:",
    "So dong pipeline da lay mau:": "Số dòng pipeline đã lấy mẫu:",
    "Chia tap chinh thuc:": "Phân chia tập theo manifest:",
    "Mau tai lai:": "Mẫu được dựng lại:",
    "So dong mau:": "Số dòng mẫu:",
    "Lop trong test:": "Số giao dịch theo lớp trong tập kiểm tra:",
    "So mau test theo lop:": "Số mẫu kiểm tra theo lớp:",
    "Cach chia:": "Cách chia:",
    "Binh thuong": "Bình thường",
    "Gian lan": "Gian lận",
    "nguong=": "ngưỡng=",
    " score kind=": " | kiểu điểm=",
    "Khong tim thay metric chinh thuc": "Không tìm thấy metric chính thức",
    "Da luu bieu do:": "Đã lưu biểu đồ:",
    "Da luu:": "Đã lưu:",
    "Feature version:": "Phiên bản đặc trưng:",
    "So feature:": "Số đặc trưng:",
    "Threshold:": "Ngưỡng:",
    "Score sign:": "Chiều điểm:",
    "Feature names:": "Tên đặc trưng:",
    "Mo hinh:": "Mô hình:",
    "Loai diem:": "Loại điểm:",
    "F1 validation tai nguong da luu:": "F1 trên validation tại ngưỡng đã lưu:",
    "Dự đoán ngẫu nhiên": "Đường cơ sở ngẫu nhiên",
    "Mốc ngẫu nhiên": "Đường cơ sở ngẫu nhiên",
    "Ma trận nhầm lẫn \u2013 s\u1ed1 m\u1eabu ki\u1ec3m tra": "Ma trận nhầm lẫn – số mẫu kiểm tra",
    "\\u0110\\u01b0\\u1eddng Độ chính xác \\u2013 Độ bao phủ tr\\u00ean t\\u1eadp ki\\u1ec3m tra (c\\u00f3 tr\\u1ecdng s\\u1ed1)": "Đường Precision–Recall trên tập kiểm tra (có trọng số)",
    "chua lam tron": "chưa làm tròn",
    "cung feature": "cùng bộ đặc trưng",
    "giu precision day du": "giữ độ chính xác đầy đủ",
    "Tinh score bang artifact va feature pipeline cua ung dung.": "Tính điểm bằng artifact và pipeline đặc trưng của ứng dụng.",
    "Tai lai dung mau va split duoc ghi trong manifest.": "Dựng lại mẫu và cách chia được ghi trong manifest.",
    "Sampling implementation duoc dung chung voi pipeline huan luyen.": "Thuật toán lấy mẫu được dùng chung với pipeline huấn luyện.",
    "Dung score chua lam tron; src.predict lam tron chi de hien thi ket qua UI.": "Dùng điểm chưa làm tròn; src.predict chỉ làm tròn khi hiển thị kết quả trên giao diện.",
    "Sai lech nho xac nhan dung tap, artifact, score sign va trong so.": "Sai lệch nhỏ cho thấy notebook dùng đúng tập dữ liệu, artifact, chiều điểm và trọng số.",
}


def main() -> None:
    for path in sorted(NOTEBOOKS.glob("*.ipynb")):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        model = MODEL_NOTEBOOKS.get(path.name, "ANN" if path.name == "02_ann.ipynb" else "Autoencoder")
        markdown_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]
        for cell, text in zip(markdown_cells, markdown_for(path.name, model)):
            cell["source"] = text.splitlines(keepends=True)

        # Hiển thị sẵn một hình tổng quan trong notebook; các hình riêng của mô hình
        # tiếp tục được tạo bởi các ô đánh giá khi người dùng chạy notebook.
        notebook["cells"] = [
            cell for cell in notebook["cells"]
            if "report_visual" not in cell.get("metadata", {}).get("tags", [])
        ]
        if path.name == "01_preprocessing_isolation_forest.ipynb":
            visual = (
                "## Hình minh họa dữ liệu và cách chia tập\n\n"
                "![Phân bố lớp trước và sau lấy mẫu](../diagrams/report/charts/01_phan_bo_lop_du_lieu.png)\n\n"
                "![Số lượng giao dịch theo tập dữ liệu](../diagrams/report/charts/02_chia_tap_theo_thoi_gian.png)\n\n"
                "Hai hình dùng số liệu trong manifest của lần huấn luyện hiện tại."
            )
        else:
            visual = (
                "## Vị trí mô hình trong kết quả so sánh\n\n"
                "![So sánh F1-score và PR-AUC giữa hai chế độ](../diagrams/report/charts/03_so_sanh_metric_pre_full.png)\n\n"
                "Các ô phía dưới tạo biểu đồ chi tiết của mô hình này khi chạy notebook."
            )
        visual_cell = {
            "cell_type": "markdown",
            "metadata": {"tags": ["report_visual"]},
            "source": visual.splitlines(keepends=True),
        }
        notebook["cells"].insert(1, visual_cell)

        setup = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code")
        code = "".join(setup["source"])
        code = re.sub(
            r'^FEATURE_SET\s*=.*$',
            'FEATURE_SET = "full"  # Chọn "pre" hoặc "full" để khớp bộ model cần đánh giá.',
            code,
            flags=re.MULTILINE,
        )
        code = code.replace(
            'MODEL_DIR = PROJECT_ROOT / "models"',
            'MODEL_DIR = PROJECT_ROOT / "models" / "pre" if FEATURE_SET == "pre" else PROJECT_ROOT / "models"',
        )
        setup["source"] = code.splitlines(keepends=True)

        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            code = re.sub(
                r"(?m)^# D.ng l.i ..ng m.u va split duoc ghi trong manifest\..*$",
                "# Dựng lại đúng mẫu và cách chia được ghi trong manifest; dùng chung thuật toán lấy mẫu của pipeline huấn luyện.",
                code,
            )
            code = re.sub(
                r"(?m)^\s+# Dung score chua l.m tr.n;.*$",
                "    # Giữ nguyên điểm chưa làm tròn; chỉ làm tròn khi giao diện hiển thị kết quả.",
                code,
            )
            code = re.sub(
                r"(?m)^\s+# Sai l.ch nho xac nhan.*$",
                "    # Sai lệch nhỏ xác nhận notebook dùng đúng tập dữ liệu, artifact, chiều điểm và trọng số.",
                code,
            )
            code = re.sub(
                r"(?m)^\s+# Duong cong va PR-AUC.*$",
                "    # Đường cong và PR-AUC có trọng số phản ánh tỷ lệ lớp của PaySim nguồn.",
                code,
            )
            for old, new in REPLACEMENTS.items():
                code = code.replace(old, new)
            cell["source"] = code.splitlines(keepends=True)
            # Không để kết quả từ lần huấn luyện trước gây nhầm với artifact hiện tại.
            cell["outputs"] = []
            cell["execution_count"] = None

        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("Đã Việt hóa và đồng bộ năm notebook.")


if __name__ == "__main__":
    main()
