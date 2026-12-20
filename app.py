from datetime import date, datetime
import json
from pathlib import Path

from html import escape
from textwrap import dedent

import numpy as np
import pandas as pd
import streamlit as st

from src.history import add_transaction, clear_transactions, get_transactions
from src.predict import (
    MODEL_FILES,
    available_models,
    available_feature_sets,
    consensus_from_results,
    load_model_artifact,
    model_dir_for_feature_set,
    predict_model_transactions,
    predict_transaction_with_all_models,
)
from src.preprocessing import (
	TRANSACTION_TYPES,
	prepare_features,
	required_input_columns,
)


st.set_page_config(
    page_title="Phát hiện gian lận",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    dedent(
        """
    <style>
    :root {
      color-scheme: dark;
      --ink: #f2f6fc;
      --muted: #a5b3c7;
      --line: #263a55;
      --paper: #101f33;
      --canvas: #081321;
      --blue: #4d8dff;
      --blue-soft: #142d50;
      --red: #ff7c82;
      --amber: #f5c76b;
    }
    html, body, [data-testid="stAppViewContainer"],
    [data-testid="stApp"] {
      background: var(--canvas);
      color: var(--ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1440px; padding: 1.35rem 2rem 3rem; }
    [data-testid="stSidebar"] {
      background: #0b1422;
      border-right: 1px solid #1d3048;
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.15rem; }
    .sidebar-brand {
      display: flex; align-items: center; gap: 10px; margin: 0 0 8px;
      color: #f2f6fc; font-size: .97rem; font-weight: 750;
    }
    .brand-mark {
      display: grid; place-items: center; width: 31px; height: 31px;
      border-radius: 8px; background: #1a3762; color: #79aaff;
      font-size: .72rem; font-weight: 800;
    }
    [data-testid="stSidebar"] [role="radiogroup"] { gap: 5px; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
      padding: 8px 10px; border-radius: 8px; color: #b8c4d6;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
      background: #172b49; color: #78aaff !important;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p { color: var(--muted); }
    h1, h2, h3, h4, label,
    [data-testid="stMarkdownContainer"] strong { color: var(--ink) !important; }
    h1 { font-size: 2rem !important; font-weight: 750 !important; letter-spacing: -.03em; }
    h2 { font-size: 1.45rem !important; font-weight: 700 !important; letter-spacing: -.02em; }
    h3 { font-size: 1.08rem !important; font-weight: 680 !important; }
    [data-testid="stMetric"] {
      min-height: 104px;
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: none;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
    [data-testid="stMetricDelta"] { color: var(--ink) !important; }
    [data-testid="stMetricLabel"] p {
      color: var(--muted) !important;
      font-size: .82rem;
      font-weight: 650;
    }
    [data-testid="stMetricValue"] { font-size: 1.9rem; font-weight: 750; }
    div[data-testid="stForm"] {
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 22px;
      box-shadow: none;
    }
    div[data-testid="stNumberInput"] input,
    div[data-testid="stDateInput"] input,
    div[data-testid="stTextInput"] input {
      background: #0b192b !important;
      color: var(--ink) !important;
      border-color: #304866 !important;
      border-radius: 8px !important;
    }
    div[data-baseweb="select"] > div {
      background: #0b192b !important;
      color: var(--ink) !important;
      border-color: #304866 !important;
      border-radius: 8px !important;
    }
    [data-testid="stNumberInput"] button {
      background: #142842 !important;
      color: var(--ink) !important;
      border-color: #304866 !important;
    }
    div.stButton > button, div.stFormSubmitButton > button {
      min-height: 2.65rem;
      border-radius: 8px;
      font-weight: 680;
      border-color: #38577e;
      color: var(--ink);
      background: #142842;
    }
    div.stFormSubmitButton > button[kind="primary"] {
      background: var(--blue);
      border-color: var(--blue);
      color: #ffffff;
    }
    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
      border-color: #78aaff;
      color: #ffffff;
    }
    [data-testid="stAlert"] {
      border-radius: 10px;
      border: 1px solid var(--line);
    }
    .daily-card, .recent-card {
      height: 100%;
      padding: 20px;
      border: 1px solid var(--line);
      border-radius: 12px;
      background: var(--paper);
      box-shadow: none;
    }
    .panel-heading { color: var(--ink); font-size: 1rem; font-weight: 700; }
    .panel-subtitle { margin-top: 4px; color: var(--muted); font-size: .8rem; }
    .trend-svg { display: block; width: 100%; height: auto; margin-top: 4px; }
    .risk-chart-row { display: flex; align-items: center; justify-content: center; gap: 24px; padding: 24px 4px 12px; }
    .risk-donut {
      display: grid; place-items: center; width: 174px; height: 174px; flex: 0 0 174px;
      border-radius: 50%; background: conic-gradient(#ff727a 0 var(--alert-share), #2877dc var(--alert-share) 100%);
    }
    .risk-donut-center {
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      width: 112px; height: 112px; border-radius: 50%; background: var(--paper);
    }
    .risk-donut-center strong { color: var(--ink); font-size: 1.55rem; }
    .risk-donut-center span { color: var(--muted); font-size: .75rem; }
    .risk-legend { display: grid; gap: 16px; min-width: 130px; }
    .risk-legend > div { display: grid; grid-template-columns: 10px 1fr auto; align-items: center; gap: 8px; color: var(--muted); font-size: .78rem; }
    .risk-legend b { color: var(--ink); font-size: .84rem; }
    .risk-dot { display: block; width: 9px; height: 9px; border-radius: 50%; }
    .alert-dot { background: #ff727a; }
    .clear-dot { background: #2877dc; }
    .daily-legend {
      display: flex; flex-wrap: wrap; gap: 16px; margin: 16px 0 18px;
      color: var(--muted); font-size: .76rem;
    }
    .legend-item { display: flex; align-items: center; gap: 7px; }
    .legend-dot { width: 9px; height: 9px; border-radius: 3px; display: inline-block; }
    .daily-row {
      display: grid; grid-template-columns: 64px minmax(40px, 1fr) 116px;
      align-items: center; gap: 12px; padding: 11px 0;
      border-top: 1px solid #1d3048;
    }
    .daily-date { color: #dce6f4; font-size: .78rem; font-weight: 650; white-space: nowrap; }
    .daily-track { display: flex; overflow: hidden; height: 9px; border-radius: 4px; background: #24364d; }
    .daily-normal { height: 100%; background: #4c83c8; }
    .daily-flagged { height: 100%; background: #f07178; }
    .daily-count { color: #dce6f4; text-align: right; white-space: nowrap; font-size: .72rem; font-weight: 650; }
    .daily-count span { color: var(--muted); font-weight: 500; }
    .recent-row {
      display: flex; justify-content: space-between; gap: 10px; padding: 13px 0;
      border-top: 1px solid #1d3048; color: #dce6f4; font-size: .8rem;
    }
    .recent-amount { color: var(--ink); font-weight: 700; white-space: nowrap; }
    .recent-date { margin-top: 4px; color: var(--muted); font-size: .72rem; }
    .status-risk { color: var(--red); font-weight: 700; }
    .status-review { color: var(--amber); font-weight: 650; }
    .empty-note {
      padding: 24px 14px; color: var(--muted); text-align: center;
      border: 1px solid var(--line); border-radius: 9px;
      background: #0b192b; font-size: .84rem;
    }
    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 9px; }
    @media (max-width: 640px) {
      .block-container { padding: 1rem 1rem 2rem; }
      .daily-card, .recent-card { padding: 15px; }
      .risk-chart-row { gap: 12px; }
      .risk-donut { width: 130px; height: 130px; flex-basis: 130px; }
      .risk-donut-center { width: 84px; height: 84px; }
      h1 { font-size: 1.65rem !important; }
    }
    </style>
    """
    ),
    unsafe_allow_html=True,
)

LANGUAGES = {"Tiếng Việt": "vi", "English": "en"}
st.session_state.setdefault("language", "vi")
st.session_state.setdefault("clear_history_confirm", False)
st.session_state.setdefault("latest_result", None)
is_english = st.session_state["language"] == "en"


def text(vietnamese, english):
    return english if is_english else vietnamese


def format_amount(value):
    return f"{round(float(value)):,.0f}".replace(",", ".")


def format_date(value):
    return pd.to_datetime(value).strftime("%d/%m/%y")


def build_trend_svg(daily):
    rows = daily.tail(14)
    totals = rows["total"].astype(int).tolist()
    alerts = rows["flagged"].astype(int).tolist()
    normal = [total - alert for total, alert in zip(totals, alerts)]
    count = len(rows)
    max_value = max(totals, default=1) or 1
    x_values = [48 + i * (624 / max(count - 1, 1)) for i in range(count)]
    y_value = lambda value: 205 - (value / max_value) * 165
    normal_points = " ".join(
        f"{x:.1f},{y_value(value):.1f}" for x, value in zip(x_values, normal)
    )
    alert_points = " ".join(
        f"{x:.1f},{y_value(value):.1f}" for x, value in zip(x_values, alerts)
    )
    grid = "".join(
        f'<line x1="48" y1="{y}" x2="672" y2="{y}" stroke="#263a55" stroke-width="1"/>'
        for y in (40, 81, 122, 163, 205)
    )
    tick_indices = sorted(set([0, count // 2, count - 1])) if count else []
    ticks = "".join(
        f'<text x="{x_values[i]:.1f}" y="235" text-anchor="middle" fill="#a5b3c7" font-size="11">{escape(format_date(rows.index[i]))}</text>'
        for i in tick_indices
    )
    return (
        '<svg class="trend-svg" viewBox="0 0 720 250" role="img" aria-label="Transaction trend">'
        + grid
        + f'<polyline points="{normal_points}" fill="none" stroke="#4d8dff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        + f'<polyline points="{alert_points}" fill="none" stroke="#ff727a" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        + ticks
        + '</svg>'
    )


@st.cache_resource
def get_model_artifacts(model_name, model_dir):
    return load_model_artifact(model_name, model_dir)


@st.cache_resource
def get_shap_explainer(model_dir):
    import shap

    recommendation_path = model_dir / "recommendation.json"
    model_name = "Random Forest"
    if recommendation_path.is_file():
        with recommendation_path.open(encoding="utf-8") as file:
            model_name = json.load(file).get("model", model_name)
    if model_name not in ("Random Forest", "XGBoost"):
        metrics_path = model_dir / "metrics.csv"
        if metrics_path.is_file():
            metrics = pd.read_csv(metrics_path)
            tree_metrics = metrics[metrics["model"].isin(("Random Forest", "XGBoost"))]
            if not tree_metrics.empty:
                model_name = tree_metrics.sort_values(
                    "validation_auc_pr", ascending=False
                ).iloc[0]["model"]
    artifact = get_model_artifacts(model_name, model_dir)
    return shap.TreeExplainer(artifact["model"]), artifact, model_name


st.title(text("Phát hiện gian lận", "Fraud detection"))
st.caption(
    text(
        "Phân tích giao dịch, xem kết quả từng mô hình và lưu lịch sử trên máy này.",
        "Review transaction signals, compare model results, and keep local history.",
    )
)

supported_feature_sets = available_feature_sets()
if not supported_feature_sets:
    st.error("No complete five-model bundle is available.")
    st.stop()
default_mode = "full" if "full" in supported_feature_sets else supported_feature_sets[0]
active_feature_set = st.selectbox(
    text("Chế độ dữ liệu", "Transaction data mode"),
    options=supported_feature_sets,
    index=supported_feature_sets.index(default_mode),
    format_func=lambda value: (
        text("Pre · trước giao dịch", "Pre · before transaction")
        if value == "pre"
        else text("Full · sau giao dịch", "Full · after transaction")
    ),
    key="feature_set_mode",
    help=text(
        "Pre chỉ dùng thông tin trước giao dịch; Full dùng thêm số dư sau giao dịch.",
        "Pre uses information available before a transaction; Full also uses post-transaction balances.",
    ),
)
active_model_dir = model_dir_for_feature_set(active_feature_set)
model_names = available_models(active_model_dir)
missing_models = [name for name in MODEL_FILES if name not in model_names]
if st.session_state.get("loaded_feature_set") != active_feature_set:
    st.session_state.latest_result = None
    st.session_state.loaded_feature_set = active_feature_set
if missing_models:
    st.error(
        text(
            "Cần đủ cả 5 mô hình đã huấn luyện để phân tích giao dịch.",
            "All five trained models are required to analyze transactions.",
        )
    )
    model_dir_argument = "models" if active_feature_set == "full" else "models/pre"
    st.code(
        f"python -m src.train_models --feature-set {active_feature_set} --model-dir {model_dir_argument}",
        language="powershell",
    )
    st.stop()

try:
    model_artifacts = {
        model_name: get_model_artifacts(model_name, active_model_dir)
        for model_name in MODEL_FILES
    }
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

feature_sets = {artifact["feature_set"] for artifact in model_artifacts.values()}
if feature_sets != {active_feature_set}:
    st.error("The selected mode does not match the loaded model artifacts.")
    st.stop()
required_columns = required_input_columns(active_feature_set)

records = [
    record for record in get_transactions()
    if record.get("feature_set", "full") == active_feature_set
]
total_count = len(records)
fraud_count = sum(bool(record["is_suspicious"]) for record in records)
fraud_rate = fraud_count / total_count if total_count else 0

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span class="brand-mark">FD</span>'
        '<span>Phát hiện gian lận</span></div>',
        unsafe_allow_html=True,
    )
    st.caption(text("GIÁM SÁT GIAO DỊCH", "TRANSACTION MONITOR"))
    selected_page = st.radio(
        text("ĐIỀU HƯỚNG", "NAVIGATION"),
        options=["overview", "analyze", "batch", "history", "algorithms", "settings"],
        format_func=lambda page: {
            "overview": text("Tổng quan", "Overview"),
            "analyze": text("Kiểm tra giao dịch", "Review transaction"),
            "batch": text("Tải file", "Batch upload"),
            "history": text("Lịch sử", "History"),
            "algorithms": text("Sơ đồ thuật toán", "Algorithm diagrams"),
            "settings": text("Cài đặt", "Settings"),
        }[page],
        label_visibility="collapsed",
        key="navigation_page",
    )
    st.divider()
    st.caption(
        text(
            f"Mô hình sẵn sàng: {len(model_names)}/5",
            f"Models ready: {len(model_names)}/5",
        )
    )

if selected_page == "overview":
    st.subheader(text("Tổng quan giao dịch", "Transaction overview"))
    st.caption(
        text(
            "Tóm tắt các giao dịch đã phân tích và cảnh báo đồng thuận.",
            "A summary of analyzed transactions and consensus alerts.",
        )
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric(text("Đã phân tích", "Analyzed"), total_count)
    metric_columns[1].metric(text("Đồng thuận cảnh báo", "Consensus alerts"), fraud_count)
    metric_columns[2].metric(
        text("Tỷ lệ cảnh báo", "Flag rate"), f"{fraud_rate:.1%}"
    )
    metric_columns[3].metric(
        text("Mô hình sẵn sàng", "Models ready"), f"{len(model_names)}/5"
    )
    st.caption(
        text(
            "Tỷ lệ cảnh báo là số giao dịch có ít nhất 3/5 mô hình đánh dấu / tổng số đã phân tích; "
            "không phải tỷ lệ gian lận thực tế.",
            "Flag rate is transactions flagged by at least 3 of 5 models divided by analyzed transactions; "
            "it is not the actual fraud prevalence.",
        )
    )
    chart_column, recent_column = st.columns([1.55, 1], gap="medium")
    daily = (
        pd.DataFrame(records)
        .assign(day=lambda frame: pd.to_datetime(frame["transaction_date"]).dt.date)
        .groupby("day")
        .agg(total=("is_suspicious", "count"), flagged=("is_suspicious", "sum"))
        .sort_index()
        if records
        else pd.DataFrame(columns=["total", "flagged"])
    )
    chart_column, recent_column = st.columns([1.7, 1], gap="medium")
    with chart_column:
        chart_svg = build_trend_svg(daily) if not daily.empty else (
            f'<div class="empty-note">{escape(text("Chưa có dữ liệu. Hãy phân tích giao dịch đầu tiên.", "No data yet. Analyze your first transaction to get started."))}</div>'
        )
        st.markdown(
            dedent(
                f"""
            <section class="daily-card trend-card">
              <div class="panel-heading">{escape(text("Xu hướng cảnh báo", "Alert trend"))}</div>
              <div class="panel-subtitle">{escape(text("Số giao dịch đã phân tích theo ngày - 14 ngày gần nhất", "Analyzed transactions by day - last 14 days"))}</div>
              <div class="daily-legend">
                <span class="legend-item"><i class="legend-dot" style="background:#ff727a"></i>{escape(text("Có cảnh báo", "Alert"))}</span>
                <span class="legend-item"><i class="legend-dot" style="background:#4d8dff"></i>{escape(text("Không cảnh báo", "No alert"))}</span>
              </div>
              {chart_svg}
            </section>
            """
            ),
            unsafe_allow_html=True,
        )
    with recent_column:
        alert_share = fraud_count / total_count if total_count else 0
        no_alert_count = total_count - fraud_count
        st.markdown(
            dedent(
                f"""
            <section class="recent-card risk-card">
              <div class="panel-heading">{escape(text("Phân bổ cảnh báo", "Alert distribution"))}</div>
              <div class="panel-subtitle">{escape(text(f"{total_count:,} giao dịch đã được phân loại", f"{total_count:,} transactions classified"))}</div>
              <div class="risk-chart-row">
                <div class="risk-donut" style="--alert-share:{alert_share * 100:.2f}%">
                  <div class="risk-donut-center"><strong>{alert_share:.0%}</strong><span>{escape(text("cảnh báo", "alerts"))}</span></div>
                </div>
                <div class="risk-legend">
                  <div><i class="risk-dot alert-dot"></i><span>{escape(text("Cảnh báo", "Alert"))}</span><b>{fraud_count:,}</b></div>
                  <div><i class="risk-dot clear-dot"></i><span>{escape(text("Không cảnh báo", "No alert"))}</span><b>{no_alert_count:,}</b></div>
                </div>
              </div>
            </section>
            """
            ),
            unsafe_allow_html=True,
        )
    if records:
        st.markdown(text("#### Giao dịch gần đây", "#### Recent transactions"))
        recent_frame = pd.DataFrame(
            [
                {
                    text("Ngày", "Date"): format_date(record["transaction_date"]),
                    text("Loại giao dịch", "Type"): record["transaction_type"],
                    text("Số tiền - PaySim", "Amount - PaySim"): format_amount(record["amount"]),
                    text("Số phiếu", "Fraud votes"): f"{record['flagged_count']}/5",
                    text("Kết quả", "Result"): text("Cảnh báo", "Alert")
                    if record["is_suspicious"]
                    else text("Không cảnh báo", "No alert"),
                }
                for record in records[:8]
            ]
        )
        st.dataframe(recent_frame, width="stretch", hide_index=True)


if selected_page == "analyze":
    st.subheader(text("Phân tích giao dịch", "Analyze a transaction"))
    st.caption(
        text(
            "Cả 5 mô hình sẽ chạy đồng thời. Lịch sử chỉ lưu trên máy đang chạy ứng dụng. "
            + ("Chế độ pre chỉ dùng dữ liệu trước giao dịch." if active_feature_set == "pre" else "Chế độ full có dùng số dư sau giao dịch."),
            "All five models run together; at least 3 flags form a consensus alert. History is saved on this computer. "
            + ("Pre mode uses only pre-transaction data." if active_feature_set == "pre" else "Full mode uses post-transaction balances."),
        )
    )
    if active_feature_set == "full":
        st.info(
            text(
                "Full cần nhập: loại giao dịch, số tiền, số dư bên gửi trước/sau và bên nhận trước/sau. Các đặc trưng cân bằng được tính tự động.",
                "Full mode inputs: transaction type, amount, and sender/receiver balances before and after. Balance features are calculated automatically.",
            )
        )
    with st.form("transaction_form"):
        st.markdown(text("##### Thông tin giao dịch", "##### Transaction details"))
        top_columns = st.columns([1.0, 1.2, 1.25])
        transaction_date = top_columns[0].date_input(
            text("Ngày giao dịch", "Transaction date"),
            format="DD/MM/YYYY",
        )
        transaction_type = top_columns[1].selectbox(
            text("Lo\u1ea1i giao d\u1ecbch", "Transaction type"),
            TRANSACTION_TYPES,
            format_func=lambda value: (
                {
                    "CASH_IN": text("N\u1ea1p ti\u1ec1n", "Cash in"),
                    "CASH_OUT": text("R\u00fat ti\u1ec1n", "Cash out"),
                    "DEBIT": text("Thanh to\u00e1n ghi n\u1ee3", "Debit"),
                    "PAYMENT": text("Thanh to\u00e1n", "Payment"),
                    "TRANSFER": text("Chuy\u1ec3n kho\u1ea3n", "Transfer"),
                }[value]
            ),
        )
        amount = top_columns[2].number_input(
            text("Số tiền giao dịch", "Transaction amount"),
            min_value=0.0,
            value=1000.0,
            step=100.0,
            format="%.0f",
        )
        st.caption(
            text(
                "Số tiền theo đơn vị PaySim; kết quả và lịch sử hiển thị dạng có dấu phân cách hàng nghìn.",
                "Amounts use PaySim units; results and history use thousands separators.",
            )
        )
        if active_feature_set == "pre":
            st.markdown(text("##### Số dư trước giao dịch", "##### Balances before the transaction"))
            input_columns = st.columns(2)
            oldbalance_org = input_columns[0].number_input(
                text("Số dư bên gửi", "Sender balance"), min_value=0.0,
                value=5000.0, step=100.0, format="%.2f",
            )
            oldbalance_dest = input_columns[1].number_input(
                text("Số dư bên nhận", "Receiver balance"), min_value=0.0,
                value=0.0, step=100.0, format="%.2f",
            )
            newbalance_orig = newbalance_dest = None
        else:
            st.markdown(text("##### Số dư trước và sau giao dịch", "##### Balances before and after"))
            input_columns = st.columns(2)
            with input_columns[0]:
                oldbalance_org = st.number_input(
                    text("Số dư bên gửi · trước", "Sender balance · before"),
                    min_value=0.0, value=5000.0, step=100.0, format="%.2f",
                )
                newbalance_orig = st.number_input(
                    text("Số dư bên gửi · sau", "Sender balance · after"),
                    min_value=0.0, value=4000.0, step=100.0, format="%.2f",
                )
            with input_columns[1]:
                oldbalance_dest = st.number_input(
                    text("Số dư bên nhận · trước", "Receiver balance · before"),
                    min_value=0.0, value=0.0, step=100.0, format="%.2f",
                )
                newbalance_dest = st.number_input(
                    text("Số dư bên nhận · sau", "Receiver balance · after"),
                    min_value=0.0, value=1000.0, step=100.0, format="%.2f",
                )
        submitted = st.form_submit_button(
            text("Phân tích với 5 mô hình", "Analyze with all 5 models"),
            type="primary",
            width="stretch",
        )

    if submitted:
        try:
            transaction_values = {
                "type": transaction_type,
                "amount": amount,
                "oldbalanceOrg": oldbalance_org,
                "oldbalanceDest": oldbalance_dest,
            }
            if active_feature_set == "full":
                transaction_values.update(
                    {
                        "newbalanceOrig": newbalance_orig,
                        "newbalanceDest": newbalance_dest,
                    }
                )
            transaction = pd.DataFrame([transaction_values])
            results = predict_transaction_with_all_models(
                transaction, model_artifacts
            )
            consensus = consensus_from_results(results)
            flagged_count = consensus["flagged_count"]
            consensus_alert = consensus["is_suspicious"]
            record = {
                "transaction_date": transaction_date.isoformat(),
                "created_at": pd.Timestamp.now().isoformat(),
                "feature_set": active_feature_set,
                "unit": "PaySim dataset units",
                "amount": amount,
                "transaction_type": transaction_type,
                "is_suspicious": consensus_alert,
                "flagged_count": flagged_count,
                "transaction": {
                    key: value
                    for key, value in transaction_values.items()
                    if key != "type"
                },
                "results": results,
            }
            add_transaction(record)
            st.session_state["latest_result"] = record
            st.rerun()
        except (ValueError, FileNotFoundError) as error:
            st.error(str(error))

    latest_result = st.session_state["latest_result"]
    if latest_result:
        flagged_count = latest_result["flagged_count"]
        if latest_result["is_suspicious"]:
            st.error(
                text(
                    "CẢNH BÁO ĐỒNG THUẬN: Ít nhất 3/5 mô hình đánh dấu giao dịch — cần rà soát.",
                    "CONSENSUS ALERT: At least 3 of 5 models flagged this transaction — review it.",
                )
            )
        else:
            st.warning(
                text(
                    f"CHƯA ĐỦ ĐỒNG THUẬN: {flagged_count}/5 mô hình cảnh báo. "
                    "Không thể kết luận có gian lận; điều này cũng không chứng minh giao dịch an toàn.",
                    f"INSUFFICIENT CONSENSUS: {flagged_count}/5 models flagged it. "
                    "Fraud cannot be concluded, and this does not prove the transaction is safe.",
                )
            )
        st.caption(
            text(
                f"Đã phân tích {format_date(latest_result['transaction_date'])} · "
                f"{format_amount(latest_result['amount'])}.",
                f"Analyzed {format_date(latest_result['transaction_date'])} · "
                f"{format_amount(latest_result['amount'])}.",
            )
        )
        results_frame = pd.DataFrame(
            [
                {
                    text("Mô hình", "Model"): result["model_name"],
                    text("Điểm", "Score"): result["score"],
                    text("Ngưỡng", "Threshold"): result["threshold"],
                    text("Mô hình vượt ngưỡng", "Model threshold crossed"): (
                        text("Có", "Yes")
                        if result["model_score_suspicious"]
                        else text("Không", "No")
                    ),
                    text("Mẫu số dư (tham khảo)", "Balance pattern (info)"): (
                        text("Khớp", "Matched")
                        if result["rule_match"]
                        else text("Không", "No")
                    ),
                    text("Kết quả", "Result"): (
                        text("Có cảnh báo", "Flagged")
                        if result["is_suspicious"]
                        else text("Không cảnh báo", "Not flagged")
                    ),
                }
                for result in latest_result["results"]
            ]
        )
        st.dataframe(
            results_frame.style.format(
                {
                    text("Điểm", "Score"): "{:.6f}",
                    text("Ngưỡng", "Threshold"): "{:.6f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            text(
                "Điểm của mỗi mô hình dùng thang đo riêng và không phải xác suất. Cảnh báo tổng hợp xuất hiện khi ít nhất 3/5 mô hình vượt ngưỡng; mẫu số dư chỉ để tham khảo.",
                "Each model uses its own score scale; scores are not probabilities. A consensus alert requires at least 3 of 5 models to cross their thresholds. The balance pattern is informational only.",
            )
        )

        with st.expander(
            text("Vì sao hệ thống đưa ra cảnh báo?", "Why did the system flag it?"),
            expanded=bool(latest_result["is_suspicious"]),
        ):
            if not latest_result["is_suspicious"]:
                st.info(
                    text(
                        "Giao dịch chưa đạt ngưỡng cảnh báo đồng thuận 3/5. Chưa có kết luận gian lận để giải thích.",
                        "This transaction did not reach the 3-of-5 alert threshold, so there is no consensus alert to explain.",
                    )
                )
            else:
                st.caption(
                    text(
                        "Biểu đồ SHAP giải thích model dạng cây có PR-AUC validation cao nhất trong chế độ đang chọn. Giá trị đẩy điểm lên làm tăng xu hướng cảnh báo; giá trị kéo xuống làm giảm xu hướng đó.",
                        "SHAP explains the tree model with the highest validation PR-AUC in the selected mode. Positive contributions push toward an alert; negative contributions push away from it.",
                    )
                )
                try:
                    import matplotlib.pyplot as plt
                    import shap

                    explainer, artifact, explained_model_name = get_shap_explainer(
                        active_model_dir
                    )
                    raw_transaction = dict(latest_result["transaction"])
                    raw_transaction["type"] = latest_result["transaction_type"]
                    transaction_frame = pd.DataFrame([raw_transaction])
                    prepared = prepare_features(
                        transaction_frame,
                        artifact["feature_version"],
                        feature_set=artifact["feature_set"],
                    ).reindex(columns=artifact["feature_names"], fill_value=0)
                    scaled = artifact["scaler"].transform(prepared)
                    shap_values = explainer.shap_values(
                        scaled, check_additivity=False
                    )
                    expected_value = np.asarray(explainer.expected_value)
                    if isinstance(shap_values, list):
                        contribution_values = np.asarray(shap_values[1])[0]
                    else:
                        shap_array = np.asarray(shap_values)
                        if shap_array.ndim == 3:
                            contribution_values = shap_array[0, :, 1]
                        elif shap_array.ndim == 2:
                            contribution_values = shap_array[0]
                        else:
                            raise ValueError("Unsupported SHAP output shape.")
                    base_value = (
                        float(expected_value[1])
                        if expected_value.ndim > 0 and expected_value.size > 1
                        else float(expected_value.reshape(-1)[0])
                    )
                    readable_names = {
                        "amount": text("Số tiền (log)", "Amount (log)"),
                        "oldbalanceOrg": text("Số dư gửi trước (log)", "Sender balance before (log)"),
                        "newbalanceOrig": text("Số dư gửi sau (log)", "Sender balance after (log)"),
                        "oldbalanceDest": text("Số dư nhận trước (log)", "Receiver balance before (log)"),
                        "newbalanceDest": text("Số dư nhận sau (log)", "Receiver balance after (log)"),
                        "errorBalanceOrig": text("Sai lệch số dư gửi", "Sender balance error"),
                        "errorBalanceDest": text("Sai lệch số dư nhận", "Receiver balance error"),
                        "orig_diff": text("Chênh lệch số dư gửi", "Sender balance change"),
                        "dest_diff": text("Chênh lệch số dư nhận", "Receiver balance change"),
                    }
                    feature_names = [
                        readable_names.get(
                            name,
                            text("Loại: ", "Type: ") + name.removeprefix("type_"),
                        )
                        for name in prepared.columns
                    ]
                    explanation = shap.Explanation(
                        values=contribution_values,
                        base_values=base_value,
                        data=prepared.iloc[0].to_numpy(dtype=float),
                        feature_names=feature_names,
                    )
                    shap.plots.waterfall(explanation, max_display=10, show=False)
                    figure = plt.gcf()
                    figure.patch.set_facecolor("#101f33")
                    for axis in figure.axes:
                        axis.set_facecolor("#101f33")
                        axis.tick_params(colors="#edf3fc")
                        for label in axis.texts:
                            label.set_color("#edf3fc")
                    st.pyplot(figure, clear_figure=True, width="stretch")
                    st.caption(
                        text(
                            f"Model được giải thích: {explained_model_name}. Tài khoản nhận mới tạo không phải feature trong bộ dữ liệu này nên không thể dùng làm lý do.",
                            f"Explained model: {explained_model_name}. Receiver account age is not available as a feature in this dataset.",
                        )
                    )
                except ImportError:
                    st.error(
                        text(
                            "Thiếu thư viện SHAP. Chạy `python -m pip install -r requirements.txt` rồi tải lại trang.",
                            "SHAP is not installed. Run `python -m pip install -r requirements.txt` and reload the page.",
                        )
                    )
                except Exception as error:
                    st.error(
                        text("Không tạo được biểu đồ SHAP: ", "Could not create the SHAP plot: ")
                        + str(error)
                    )

if selected_page == "batch":
    st.subheader(text("Dự đoán hàng loạt", "Batch prediction"))
    st.caption(
        text(
            "Tải lên tối đa 1.000 giao dịch CSV hoặc Excel. Tệp cần có đủ các cột đầu vào bên dưới.",
            "Upload up to 1,000 transactions as CSV or Excel. The file must include the required input columns.",
        )
    )
    if active_feature_set == "full":
        st.info(
            text(
                "Chế độ full cần loại giao dịch, số tiền và số dư của bên gửi/bên nhận trước và sau giao dịch. Các đặc trưng cân bằng được tính tự động; không cần nhập mã tài khoản hay nhãn isFraud.",
                "Full mode requires transaction type, amount, and sender/receiver balances before and after the transaction. Balance features are calculated automatically; account IDs and the isFraud label are not model inputs.",
            )
        )
    else:
        st.info(
            text(
                "Chế độ pre chỉ cần loại giao dịch, số tiền và số dư trước giao dịch của bên gửi/bên nhận.",
                "Pre mode requires transaction type, amount, and sender/receiver balances before the transaction.",
            )
        )
    uploaded_file = st.file_uploader(
        text("Chọn file giao dịch", "Choose a transaction file"),
        type=["csv", "xlsx"],
        key="batch_upload",
    )
    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".xlsx"):
                batch_input = pd.read_excel(uploaded_file)
            else:
                batch_input = pd.read_csv(uploaded_file)
            if not 1 <= len(batch_input) <= 1000:
                raise ValueError("File must contain between 1 and 1,000 rows.")
            missing_columns = [
                column for column in required_columns if column not in batch_input.columns
            ]
            if missing_columns:
                raise ValueError(
                    "Missing required columns: " + ", ".join(missing_columns)
                )
            output = batch_input.copy()
            vote_columns = []
            for model_name, artifact in model_artifacts.items():
                model_predictions = predict_model_transactions(batch_input, artifact)
                safe_name = model_name.lower().replace(" ", "_")
                output[f"{safe_name}_score"] = model_predictions["score"].to_numpy()
                flag_column = f"{safe_name}_flagged"
                output[flag_column] = model_predictions["is_suspicious"].to_numpy()
                vote_columns.append(flag_column)
            output["models_flagged"] = output[vote_columns].sum(axis=1)
            output["consensus_alert"] = output["models_flagged"] >= 3
            output["feature_set"] = active_feature_set
            output["conclusion"] = np.where(
                output["consensus_alert"],
                text("Cần rà soát", "Review alert"),
                text("Chưa có cảnh báo", "No consensus alert"),
            )
            st.success(
                text(
                    f"Đã phân tích {len(output):,} giao dịch.",
                    f"Analyzed {len(output):,} transactions.",
                )
            )
            summary = st.columns(3)
            alert_count = int(output["consensus_alert"].sum())
            summary[0].metric(text("Tổng giao dịch", "Transactions"), len(output))
            summary[1].metric(text("Cần rà soát", "Review alerts"), alert_count)
            summary[2].metric(
                text("Tỷ lệ cảnh báo", "Alert rate"),
                f"{alert_count / len(output):.1%}",
            )
            st.dataframe(output.head(100), width="stretch", height=420)
            st.download_button(
                text("Tải kết quả CSV", "Download results as CSV"),
                data=output.to_csv(index=False).encode("utf-8-sig"),
                file_name="fraud_detection_results.csv",
                mime="text/csv",
                key="batch_results_download",
            )
        except (ValueError, ImportError) as error:
            st.error(str(error))

if selected_page == "history":
    st.subheader(text("Lịch sử giao dịch", "Transaction history"))
    st.caption(
        text(
            "Lịch sử lưu cục bộ trên máy chạy Streamlit.",
            "History is stored locally on the computer running Streamlit.",
        )
    )
    if records:
        history_frame = pd.DataFrame(
            [
                {
                    text("Ngày", "Date"): format_date(record["transaction_date"]),
                    text("Loại giao dịch", "Type"): record["transaction_type"],
                    text("Số tiền", "Amount"): format_amount(record["amount"]),
                    text("Cảnh báo", "Alerts"): (
                        f"{record['flagged_count']}/5"
                    ),
                    text("Kết luận", "Conclusion"): (
                        text("Rủi ro", "Risk")
                        if record["is_suspicious"]
                        else text("Chưa đủ đồng thuận", "No consensus")
                    ),
                }
                for record in records
            ]
        )
        st.dataframe(history_frame, width="stretch", hide_index=True)
        for index, record in enumerate(records):
            with st.expander(
                f"{format_date(record['transaction_date'])} · "
                f"{format_amount(record['amount'])} · "
                f"{record['flagged_count']}/5"
            ):
                transaction = record["transaction"]
                sender_balance = (
                    f"{format_amount(transaction['oldbalanceOrg'])} → "
                    f"{format_amount(transaction['newbalanceOrig'])}"
                    if transaction.get("newbalanceOrig") is not None
                    else format_amount(transaction["oldbalanceOrg"])
                )
                receiver_balance = (
                    f"{format_amount(transaction['oldbalanceDest'])} → "
                    f"{format_amount(transaction['newbalanceDest'])}"
                    if transaction.get("newbalanceDest") is not None
                    else format_amount(transaction["oldbalanceDest"])
                )
                st.caption(
                    text(
                        f"Người gửi (trước → sau): {sender_balance} · "
                        f"Người nhận (trước → sau): {receiver_balance}",
                        f"Sender (before → after): {sender_balance} · "
                        f"Receiver (before → after): {receiver_balance}",
                    )
                )
                detail_rows = [
                    {
                        text("Mô hình", "Model"): result["model_name"],
                        text("Điểm", "Score"): result["score"],
                        text("Ngưỡng", "Threshold"): result["threshold"],
                        text("Kết quả", "Result"): (
                            text("Có cảnh báo", "Flagged")
                            if result["is_suspicious"]
                            else text("Không cảnh báo", "Not flagged")
                        ),
                    }
                    for result in record["results"]
                ]
                st.dataframe(
                    pd.DataFrame(detail_rows),
                    width="stretch",
                    hide_index=True,
                    key=f"history-{index}",
                )
    else:
        st.info(text("Chưa có giao dịch nào được lưu.", "No saved transactions yet."))
    if st.button(
        text("Xóa toàn bộ lịch sử", "Clear all history"),
        disabled=not records,
    ):
        st.session_state["clear_history_confirm"] = True
    if st.session_state["clear_history_confirm"]:
        st.warning(
            text(
                "Thao tác này xóa lịch sử trên máy này.",
                "This deletes the history stored on this computer.",
            )
        )
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button(text("Xác nhận xóa", "Confirm delete"), type="primary"):
            clear_transactions()
            st.session_state["clear_history_confirm"] = False
            st.session_state["latest_result"] = None
            st.rerun()
        if cancel_col.button(text("Hủy", "Cancel")):
            st.session_state["clear_history_confirm"] = False
            st.rerun()

if selected_page == "algorithms":
    st.subheader(text("Sơ đồ hoạt động của 5 thuật toán", "Five model flow diagrams"))
    diagram_dir = Path(__file__).resolve().parent / "diagrams" / "algorithms"
    diagram_labels = {
        "isolation_forest": "Isolation Forest",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "autoencoder": "Autoencoder",
        "ann": "ANN",
    }
    for slug, label in diagram_labels.items():
        image_path = diagram_dir / f"{slug}.png"
        if image_path.is_file():
            st.image(str(image_path), caption=label, use_container_width=True)
        else:
            st.info(
                text(
                    "Chạy `python -m src.make_diagrams` để tạo sơ đồ.",
                    "Run `python -m src.make_diagrams` to create the diagrams.",
                )
            )


if selected_page == "settings":
    st.subheader(text("Cài đặt", "Settings"))
    st.selectbox(
        text("Ngôn ngữ giao diện", "Interface language"),
        options=list(LANGUAGES.values()),
        format_func=lambda value: "Tiếng Việt" if value == "vi" else "English",
        key="language",
    )
    st.info(
        text(
            "Lịch sử giao dịch được lưu trên máy chạy Streamlit tại thư mục dữ liệu người dùng. "
            "Chuyển ngôn ngữ không xóa lịch sử.",
            "Transaction history is stored on the computer running Streamlit in its user data folder. "
            "Changing language does not delete history.",
        )
    )
    st.caption(
        text(
            "Số tiền hiển thị theo đơn vị của bộ dữ liệu PaySim. Điểm mô hình không phải xác suất.",
            "Amounts use PaySim dataset units. Model scores are not probabilities.",
        )
    )
