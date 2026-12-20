import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
	average_precision_score,
	confusion_matrix,
	f1_score,
	precision_score,
	precision_recall_curve,
	recall_score,
	roc_auc_score,
	roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
	CURRENT_FEATURE_VERSION,
	FEATURE_SETS,
	prepare_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "PS_20174392719_1491204439457_log.csv"
MODEL_DIR = PROJECT_ROOT / "models"
CSV_CHUNK_ROWS = 200_000
MEMORY_RESERVE_BYTES = 512 * 1024 * 1024
ESTIMATED_BYTES_PER_ROW = 2_048
MAX_TRAINING_ROWS = 1_000_000
TRAINING_COLUMNS = (
	"step",
	"type",
	"amount",
	"oldbalanceOrg",
	"newbalanceOrig",
	"oldbalanceDest",
	"newbalanceDest",
	"isFraud",
)


def _sha256_file(path):
	digest = hashlib.sha256()
	with Path(path).open("rb") as file:
		for chunk in iter(lambda: file.read(1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def _parse_rows(value):
	if value.lower() in ("all", "auto"):
		return None
	try:
		rows = int(value)
	except ValueError as error:
		raise argparse.ArgumentTypeError(
			"rows must be a positive integer, 'auto', or 'all'."
		) from error
	if rows < 1:
		raise argparse.ArgumentTypeError(
			"rows must be a positive integer, 'auto', or 'all'."
		)
	return rows


def _parse_positive_rows(value):
	try:
		rows = int(value)
	except ValueError as error:
		raise argparse.ArgumentTypeError(
			"first-rows must be a positive integer."
		) from error
	if rows < 1:
		raise argparse.ArgumentTypeError(
			"first-rows must be a positive integer."
		)
	return rows


def _class_counts(labels):
	counts = labels.value_counts()
	return {
		"normal": int(counts.get(0, 0)),
		"fraud": int(counts.get(1, 0)),
	}


def _population_weights(labels, source_counts, sample_counts):
	labels = np.asarray(labels)
	return np.where(
		labels == 0,
		source_counts[0] / sample_counts["normal"],
		source_counts[1] / sample_counts["fraud"],
	)


def _profile_from_step_counts(step_counts):
	"""Build source-population time boundaries and class counts by period."""
	total_rows = sum(sum(counts) for counts in step_counts.values())
	if total_rows < 3:
		raise ValueError("At least three source rows are required for temporal splits.")
	ordered_steps = sorted(step_counts)

	def value_at_rank(rank):
		cumulative = 0
		for step in ordered_steps:
			count = sum(step_counts[step])
			if rank < cumulative + count:
				return float(step)
			cumulative += count
		return float(ordered_steps[-1])

	def quantile(q):
		position = (total_rows - 1) * q
		lower_rank = int(np.floor(position))
		upper_rank = int(np.ceil(position))
		fraction = position - lower_rank
		return value_at_rank(lower_rank) * (1 - fraction) + value_at_rank(upper_rank) * fraction

	first_boundary, second_boundary = quantile(0.70), quantile(0.85)
	class_counts = {
		name: {"normal": 0, "fraud": 0}
		for name in ("train", "validation", "test")
	}
	row_counts = {name: 0 for name in class_counts}
	for step, counts in step_counts.items():
		name = (
			"train" if step <= first_boundary
			else "validation" if step <= second_boundary
			else "test"
		)
		row_counts[name] += sum(counts)
		class_counts[name]["normal"] += int(counts[0])
		class_counts[name]["fraud"] += int(counts[1])
	if any(row_counts[name] == 0 for name in row_counts):
		raise ValueError("Could not form non-empty train, validation, and test periods.")
	return {
		"boundaries": [first_boundary, second_boundary],
		"rows": row_counts,
		"class_counts": class_counts,
		"total_rows": total_rows,
	}


def _read_population_profile(limit_rows=None):
	"""Count source rows and labels by simulation step with bounded memory."""
	step_counts = {}
	reader = pd.read_csv(
		DATA_PATH,
		usecols=["step", "isFraud"],
		chunksize=CSV_CHUNK_ROWS,
	)
	rows_seen = 0
	for chunk in reader:
		if limit_rows is not None:
			remaining = limit_rows - rows_seen
			if remaining <= 0:
				break
			chunk = chunk.iloc[:remaining]
		steps = pd.to_numeric(chunk["step"], errors="raise")
		labels = chunk["isFraud"]
		if (
			steps.isna().any()
			or not np.isfinite(steps.to_numpy(dtype=float)).all()
			or labels.isna().any()
			or not labels.isin((0, 1)).all()
		):
			raise ValueError("The 'step' and 'isFraud' columns must contain valid values.")
		grouped = pd.DataFrame({"step": steps, "label": labels}).groupby(
			["step", "label"], sort=False
		).size()
		for (step, label), count in grouped.items():
			step_counts.setdefault(float(step), [0, 0])[int(label)] += int(count)
		rows_seen += len(chunk)
	return _profile_from_step_counts(step_counts)


def _temporal_buckets(steps, boundaries):
	steps = np.asarray(steps, dtype=float)
	return np.where(steps <= boundaries[0], 0, np.where(steps <= boundaries[1], 1, 2))


def _temporal_split(data, profile):
	buckets = _temporal_buckets(data["step"], profile["boundaries"])
	parts = tuple(data.iloc[np.flatnonzero(buckets == index)] for index in range(3))
	for name, part in zip(("train", "validation", "test"), parts):
		if part["isFraud"].nunique() < 2:
			raise ValueError(
				f"The {name} time period has only one class in the selected sample. "
				"Increase --rows or use --split-strategy stratified."
			)
	return parts


def _temporal_population_weights(labels, steps, profile):
	buckets = _temporal_buckets(steps, profile["boundaries"])
	labels = np.asarray(labels, dtype=int)
	weights = np.empty(len(labels), dtype=float)
	class_names = ("normal", "fraud")
	period_names = ("train", "validation", "test")
	for bucket, period in enumerate(period_names):
		period_mask = buckets == bucket
		for label, class_name in enumerate(class_names):
			mask = period_mask & (labels == label)
			if not mask.any():
				continue
			sample_count = int(mask.sum())
			source_count = profile["class_counts"][period][class_name]
			if source_count == 0:
				weights[mask] = 0.0
			else:
				weights[mask] = source_count / sample_count
	return weights


def _available_memory_bytes():
	windll = getattr(ctypes, "windll", None)
	if windll is not None:
		class MemoryStatus(ctypes.Structure):
			_fields_ = [
				("dwLength", ctypes.c_ulong),
				("dwMemoryLoad", ctypes.c_ulong),
				("ullTotalPhys", ctypes.c_ulonglong),
				("ullAvailPhys", ctypes.c_ulonglong),
				("ullTotalPageFile", ctypes.c_ulonglong),
				("ullAvailPageFile", ctypes.c_ulonglong),
				("ullTotalVirtual", ctypes.c_ulonglong),
				("ullAvailVirtual", ctypes.c_ulonglong),
				("ullAvailExtendedVirtual", ctypes.c_ulonglong),
			]

		status = MemoryStatus()
		status.dwLength = ctypes.sizeof(MemoryStatus)
		if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
			raise OSError("Could not read available physical memory.")
		return int(status.ullAvailPhys)

	sysconf = getattr(os, "sysconf", None)
	if sysconf is None:
		raise OSError("Could not read available physical memory on this platform.")
	page_size = sysconf("SC_PAGE_SIZE")
	available_pages = sysconf("SC_AVPHYS_PAGES")
	return page_size * available_pages


def _safe_row_limit(available=None):
	if available is None:
		available = _available_memory_bytes()
	safe_rows = min(
		MAX_TRAINING_ROWS,
		max(0, available - MEMORY_RESERVE_BYTES) // ESTIMATED_BYTES_PER_ROW,
	)
	if safe_rows < 10_000:
		raise MemoryError(
			"Not enough free RAM to safely train all five models. "
			f"Available: {available / (1024 ** 3):.2f} GB; "
			"free memory or close other applications and retry."
		)
	return int(safe_rows)


def _retain_smallest(indices, priorities, capacity):
	if len(indices) <= capacity:
		return indices, priorities
	keep = np.argpartition(priorities, capacity - 1)[:capacity]
	return indices[keep], priorities[keep]


def _stratified_sample(rows):
	rng = np.random.default_rng(42)
	reservoir_indices = {0: np.empty(0, dtype=np.int64), 1: np.empty(0, dtype=np.int64)}
	reservoir_priorities = {0: np.empty(0), 1: np.empty(0)}
	class_totals = {0: 0, 1: 0}
	total_rows = 0

	for chunk in pd.read_csv(
		DATA_PATH, usecols=["isFraud"], chunksize=CSV_CHUNK_ROWS
	):
		values = chunk["isFraud"].to_numpy()
		if pd.isna(values).any() or not np.isin(values, (0, 1)).all():
			raise ValueError(
				"The 'isFraud' column must contain only non-missing 0/1 labels."
			)
		values = values.astype(np.int8, copy=False)
		priorities = rng.random(len(values))
		row_indices = np.arange(total_rows, total_rows + len(values), dtype=np.int64)

		for label in (0, 1):
			mask = values == label
			class_indices = row_indices[mask]
			class_priorities = priorities[mask]
			class_totals[label] += len(class_indices)
			candidate_indices = np.concatenate(
				(reservoir_indices[label], class_indices)
			)
			candidate_priorities = np.concatenate(
				(reservoir_priorities[label], class_priorities)
			)
			reservoir_indices[label], reservoir_priorities[label] = _retain_smallest(
				candidate_indices, candidate_priorities, rows
			)
		total_rows += len(values)

	if class_totals[0] == 0 or class_totals[1] == 0:
		raise ValueError("Training data must contain both normal and fraudulent rows.")

	sample_rows = min(rows, total_rows)
	fraud_rows = min(
		class_totals[1], max(1, sample_rows - max(10, sample_rows // 10))
	)
	normal_rows = min(sample_rows - fraud_rows, class_totals[0])

	selected = []
	for label, count in ((0, normal_rows), (1, fraud_rows)):
		indices, priorities = _retain_smallest(
			reservoir_indices[label], reservoir_priorities[label], count
		)
		selected.append(indices)
	selected_indices = np.sort(np.concatenate(selected))

	selected_chunks = []
	offset = 0
	for chunk in pd.read_csv(
		DATA_PATH, usecols=list(TRAINING_COLUMNS), chunksize=CSV_CHUNK_ROWS
	):
		chunk.index = np.arange(offset, offset + len(chunk), dtype=np.int64)
		start = np.searchsorted(selected_indices, offset, side="left")
		end = np.searchsorted(selected_indices, offset + len(chunk), side="left")
		if end > start:
			local_indices = selected_indices[start:end] - offset
			selected_chunks.append(chunk.iloc[local_indices])
		offset += len(chunk)

	if not selected_chunks:
		raise ValueError("No rows were selected from the training data.")
	data = pd.concat(selected_chunks)
	return data, total_rows, class_totals


def _first_rows(rows):
	data = pd.read_csv(DATA_PATH, usecols=list(TRAINING_COLUMNS), nrows=rows)
	if len(data) != rows:
		raise ValueError(
			f"Requested the first {rows:,} rows, but the dataset contains "
			f"only {len(data):,} rows."
		)
	labels = data["isFraud"]
	if labels.isna().any() or not labels.isin((0, 1)).all():
		raise ValueError(
			"The 'isFraud' column must contain only non-missing 0/1 labels."
		)
	prefix_class_counts = _class_counts(labels)

	total_rows = 0
	full_class_counts = {0: 0, 1: 0}
	for chunk in pd.read_csv(
		DATA_PATH, usecols=["isFraud"], chunksize=CSV_CHUNK_ROWS
	):
		values = chunk["isFraud"].to_numpy()
		if pd.isna(values).any() or not np.isin(values, (0, 1)).all():
			raise ValueError(
				"The 'isFraud' column must contain only non-missing 0/1 labels."
			)
		full_class_counts[0] += int(np.count_nonzero(values == 0))
		full_class_counts[1] += int(np.count_nonzero(values == 1))
		total_rows += len(values)

	return (
		data,
		total_rows,
		{
			0: prefix_class_counts["normal"],
			1: prefix_class_counts["fraud"],
		},
		full_class_counts,
	)


def _best_threshold(labels, scores, sample_weight=None):
	precision, recall, thresholds = precision_recall_curve(
		labels, scores, sample_weight=sample_weight
	)
	if not len(thresholds):
		return 0.5
	f1_values = 2 * precision[:-1] * recall[:-1] / (
		precision[:-1] + recall[:-1] + 1e-12
	)
	return float(thresholds[int(np.argmax(f1_values))])


def _threshold_for_recall(labels, scores, target_recall, sample_weight=None):
	labels = np.asarray(labels)
	scores = np.asarray(scores)
	if not np.any(labels == 1):
		raise ValueError("Cannot target recall without positive validation rows.")
	_, recall, thresholds = precision_recall_curve(
		labels, scores, sample_weight=sample_weight
	)
	eligible = np.flatnonzero(recall[:-1] >= target_recall)
	if not len(eligible):
		return float(thresholds[0])
	return float(thresholds[int(eligible[-1])])


def _best_score_sign(labels, scores, sample_weight=None):
	labels = np.asarray(labels)
	scores = np.asarray(scores)
	return (
		1
		if average_precision_score(labels, scores, sample_weight=sample_weight)
		>= average_precision_score(labels, -scores, sample_weight=sample_weight)
		else -1
	)


def _evaluate(
	name, labels, scores, threshold, sample_weight=None, predictions=None
):
	if predictions is None:
		predictions = (scores >= threshold).astype(int)
	else:
		predictions = np.asarray(predictions, dtype=int)
	tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
	weighted_tn, weighted_fp, weighted_fn, weighted_tp = confusion_matrix(
		labels,
		predictions,
		labels=[0, 1],
		sample_weight=sample_weight,
	).ravel()
	return {
		"model": name,
		"threshold": float(threshold),
		"precision": float(
			precision_score(
				labels, predictions, sample_weight=sample_weight, zero_division=0
			)
		),
		"recall": float(
			recall_score(
				labels, predictions, sample_weight=sample_weight, zero_division=0
			)
		),
		"f1_score": float(
			f1_score(labels, predictions, sample_weight=sample_weight, zero_division=0)
		),
		"auc_roc": float(roc_auc_score(labels, scores, sample_weight=sample_weight)),
		"auc_pr": float(
			average_precision_score(labels, scores, sample_weight=sample_weight)
		),
		"tn": int(tn),
		"fp": int(fp),
		"fn": int(fn),
		"tp": int(tp),
		"weighted_tn": float(weighted_tn),
		"weighted_fp": float(weighted_fp),
		"weighted_fn": float(weighted_fn),
		"weighted_tp": float(weighted_tp),
		"sample_precision": float(precision_score(labels, predictions, zero_division=0)),
		"sample_recall": float(recall_score(labels, predictions, zero_division=0)),
		"sample_f1_score": float(f1_score(labels, predictions, zero_division=0)),
		"sample_auc_pr": float(average_precision_score(labels, scores)),
	}


def _decision_metrics(labels, predictions, sample_weight=None):
	predictions = np.asarray(predictions, dtype=int)
	tn, fp, fn, tp = confusion_matrix(
		labels, predictions, labels=[0, 1]
	).ravel()
	weighted_tn, weighted_fp, weighted_fn, weighted_tp = confusion_matrix(
		labels,
		predictions,
		labels=[0, 1],
		sample_weight=sample_weight,
	).ravel()
	return {
		"precision": float(
			precision_score(
				labels, predictions, sample_weight=sample_weight, zero_division=0
			)
		),
		"recall": float(
			recall_score(
				labels, predictions, sample_weight=sample_weight, zero_division=0
			)
		),
		"f1_score": float(
			f1_score(labels, predictions, sample_weight=sample_weight, zero_division=0)
		),
		"tn": int(tn),
		"fp": int(fp),
		"fn": int(fn),
		"tp": int(tp),
		"weighted_tn": float(weighted_tn),
		"weighted_fp": float(weighted_fp),
		"weighted_fn": float(weighted_fn),
		"weighted_tp": float(weighted_tp),
	}


def _save_evaluation_figures(
	output_dir, labels, scores, thresholds, models, sample_weight, feature_names
):
	import matplotlib

	matplotlib.use("Agg")
	import matplotlib.pyplot as plt
	plt.rcParams["font.family"] = "DejaVu Sans"

	for curve_kind in ("precision_recall", "roc"):
		fig, ax = plt.subplots(figsize=(8, 6))
		for name, (_, test_scores) in scores.items():
			if curve_kind == "precision_recall":
				precision, recall, _ = precision_recall_curve(
					labels, test_scores, sample_weight=sample_weight
				)
				ax.plot(recall, precision, label=name)
				ax.set(xlabel="Độ bao phủ", ylabel="Độ chính xác")
				ax.set_title("Đường độ chính xác – độ bao phủ có trọng số trên tập kiểm tra")
			else:
				false_positive_rate, true_positive_rate, _ = roc_curve(
					labels, test_scores, sample_weight=sample_weight
				)
				ax.plot(false_positive_rate, true_positive_rate, label=name)
				ax.set(xlabel="Tỷ lệ dương tính giả", ylabel="Tỷ lệ dương tính thật")
				ax.set_title("Đường ROC có trọng số trên tập kiểm tra")
		ax.legend(loc="best")
		ax.grid(alpha=0.2)
		fig.tight_layout()
		fig.savefig(output_dir / f"{curve_kind}.png", dpi=150)
		plt.close(fig)

	fig, axes = plt.subplots(2, 3, figsize=(13, 8))
	for ax, (name, (_, test_scores)) in zip(axes.flat, scores.items()):
		predictions = np.asarray(test_scores) >= thresholds[name]
		matrix = confusion_matrix(
			labels, predictions, labels=[0, 1], sample_weight=sample_weight
		)
		row_totals = np.clip(matrix.sum(axis=1, keepdims=True), 1, None)
		ax.imshow(matrix / row_totals, cmap="Blues", vmin=0, vmax=1)
		for row in range(2):
			for column in range(2):
				ax.text(
					column,
					row,
					f"{matrix[row, column]:,.0f}",
					ha="center",
					va="center",
					color="white" if matrix[row, column] / row_totals[row, 0] > 0.5 else "black",
					fontsize=8,
				)
		ax.set_title(name)
		ax.set_xticks([0, 1], ["Bình thường", "Gian lận"])
		ax.set_yticks([0, 1], ["Bình thường", "Gian lận"])
		ax.set_xlabel("Dự đoán")
		ax.set_ylabel("Thực tế")
	axes.flat[-1].axis("off")
	fig.suptitle("Ma trận nhầm lẫn có trọng số tại ngưỡng chọn trên tập xác thực")
	fig.tight_layout()
	fig.savefig(output_dir / "confusion_matrices.png", dpi=150)
	plt.close(fig)

	importance_models = [
		(name, model)
		for name, model in models.items()
		if hasattr(model, "feature_importances_")
	]
	fig, axes = plt.subplots(
		1, len(importance_models),
		figsize=(7 * len(importance_models), 6),
		squeeze=False,
	)
	for ax, (name, model) in zip(axes[0], importance_models):
		feature_labels = {
			"amount": "Số tiền giao dịch",
			"oldbalanceOrg": "Số dư người gửi trước giao dịch",
			"newbalanceOrig": "Số dư người gửi sau giao dịch",
			"oldbalanceDest": "Số dư người nhận trước giao dịch",
			"newbalanceDest": "Số dư người nhận sau giao dịch",
			"errorOrig": "Sai lệch số dư người gửi",
			"errorDest": "Sai lệch số dư người nhận",
			"hour": "Giờ mô phỏng",
			"type_CASH_IN": "Loại giao dịch: nộp tiền",
			"type_CASH_OUT": "Loại giao dịch: rút tiền",
			"type_DEBIT": "Loại giao dịch: ghi nợ",
			"type_PAYMENT": "Loại giao dịch: thanh toán",
			"type_TRANSFER": "Loại giao dịch: chuyển tiền",
		}
		translated_features = [feature_labels.get(name, name) for name in feature_names]
		importance = pd.Series(
			model.feature_importances_, index=translated_features
		).sort_values().tail(20)
		importance.plot.barh(ax=ax, color="#3b78c8")
		ax.set_title(f"Mức độ quan trọng của đặc trưng — {name}")
		ax.set_xlabel("Mức độ quan trọng")
	fig.tight_layout()
	fig.savefig(output_dir / "feature_importance.png", dpi=150)
	plt.close(fig)


def train_model(
	rows=None,
	estimators=200,
	contamination=0.0015,
	epochs=15,
	model_dir=MODEL_DIR,
	first_rows=None,
	target_recall=None,
	split_strategy="temporal",
	feature_set="pre",
):
	if rows is not None and rows < 1:
		raise ValueError("rows must be a positive integer.")
	if first_rows is not None and first_rows < 1:
		raise ValueError("first_rows must be a positive integer.")
	if rows is not None and first_rows is not None:
		raise ValueError("rows and first_rows cannot both be specified.")
	if target_recall is not None and not 0 < target_recall <= 1:
		raise ValueError("target_recall must be greater than 0 and at most 1.")
	if split_strategy not in ("temporal", "stratified"):
		raise ValueError("split_strategy must be 'temporal' or 'stratified'.")
	if feature_set not in FEATURE_SETS:
		raise ValueError(f"feature_set must be one of: {', '.join(FEATURE_SETS)}.")
	if estimators < 1:
		raise ValueError("estimators must be a positive integer.")
	if epochs < 1:
		raise ValueError("epochs must be a positive integer.")
	if not 0 < contamination <= 0.5:
		raise ValueError("contamination must be greater than 0 and at most 0.5.")

	if not DATA_PATH.exists():
		raise FileNotFoundError(f"Training data was not found: {DATA_PATH}")

	dataset_sha256 = _sha256_file(DATA_PATH)
	dataset_stat = DATA_PATH.stat()
	available_memory_at_start = _available_memory_bytes()
	safe_rows = _safe_row_limit(available_memory_at_start)
	if first_rows is None:
		requested_rows = safe_rows if rows is None else rows
		if requested_rows > safe_rows:
			print(
				f"Requested {requested_rows:,} rows, capped at {safe_rows:,} "
				"to preserve a RAM reserve."
			)
			requested_rows = safe_rows
		data, rows_in_file, source_class_counts = _stratified_sample(
			requested_rows
		)
		full_source_class_counts = source_class_counts
		row_selection = (
			"all_rows"
			if len(data) == rows_in_file
			else "all_fraud_stratified_normal_sample"
		)
	else:
		if first_rows > safe_rows:
			raise MemoryError(
				f"Requested the first {first_rows:,} rows, but only "
				f"{safe_rows:,} rows fit the current RAM safety limit."
			)
		requested_rows = first_rows
		(
			data,
			rows_in_file,
			source_class_counts,
			full_source_class_counts,
		) = _first_rows(first_rows)
		row_selection = f"first_{first_rows}_rows"

	labels = data["isFraud"]
	if labels.isna().any() or not labels.isin((0, 1)).all():
		raise ValueError("The 'isFraud' column must contain only non-missing 0/1 labels.")
	labels = labels.astype(int)
	if labels.nunique() != 2:
		raise ValueError("Training data must contain both normal and fraudulent rows.")
	if labels.value_counts().min() < 10:
		raise ValueError(
			"Training data must contain at least 10 rows from each class "
			"for stratified train/validation/test splits."
		)

	population_profile = (
		_read_population_profile(limit_rows=first_rows)
		if split_strategy == "temporal"
		else None
	)
	features = prepare_features(
		data, CURRENT_FEATURE_VERSION, feature_set=feature_set
	)
	if not np.isfinite(features.to_numpy(dtype=float)).all():
		raise ValueError("Prepared training features must contain only finite values.")
	if split_strategy == "temporal":
		train_data, validation_data, test_data = _temporal_split(
			data, population_profile
		)
		X_fit, y_fit = features.loc[train_data.index], train_data["isFraud"].astype(int)
		X_validation, y_validation = (
			features.loc[validation_data.index], validation_data["isFraud"].astype(int)
		)
		X_test, y_test = features.loc[test_data.index], test_data["isFraud"].astype(int)
	else:
		X_fit, X_holdout, y_fit, y_holdout = train_test_split(
			features,
			labels,
			test_size=0.2,
			random_state=42,
			stratify=labels,
		)
		X_validation, X_test, y_validation, y_test = train_test_split(
			X_holdout,
			y_holdout,
			test_size=0.5,
			random_state=42,
			stratify=y_holdout,
		)
	split_counts = {
		"train": {"rows": len(y_fit), **_class_counts(y_fit)},
		"validation": {"rows": len(y_validation), **_class_counts(y_validation)},
		"test": {"rows": len(y_test), **_class_counts(y_test)},
	}
	if split_strategy == "temporal":
		validation_weights = _temporal_population_weights(
			y_validation,
			data.loc[X_validation.index, "step"],
			population_profile,
		)
		test_weights = _temporal_population_weights(
			y_test, data.loc[X_test.index, "step"], population_profile
		)
	else:
		sample_class_counts = _class_counts(labels)
		validation_weights = _population_weights(
			y_validation, source_class_counts, sample_class_counts
		)
		test_weights = _population_weights(y_test, source_class_counts, sample_class_counts)
	scaler = StandardScaler()
	X_fit_scaled = scaler.fit_transform(X_fit)
	X_validation_scaled = scaler.transform(X_validation)
	X_test_scaled = scaler.transform(X_test)
	negative_count = int((y_fit == 0).sum())
	positive_count = int((y_fit == 1).sum())
	class_weight = min(negative_count / max(positive_count, 1), 100.0)
	models = {}
	scores = {}
	score_signs = {}

	isolation_forest = IsolationForest(
		n_estimators=estimators,
		max_samples="auto",
		contamination=contamination,
		random_state=42,
		n_jobs=1,
	)
	isolation_forest.fit(X_fit_scaled[np.asarray(y_fit == 0)])
	models["Isolation Forest"] = isolation_forest
	validation_if_scores = isolation_forest.decision_function(X_validation_scaled)
	test_if_scores = isolation_forest.decision_function(X_test_scaled)
	score_signs["Isolation Forest"] = _best_score_sign(
		y_validation, validation_if_scores, sample_weight=validation_weights
	)
	scores["Isolation Forest"] = (
		validation_if_scores * score_signs["Isolation Forest"],
		test_if_scores * score_signs["Isolation Forest"],
	)

	random_forest = RandomForestClassifier(
		n_estimators=estimators,
		max_depth=18,
		min_samples_leaf=2,
		class_weight="balanced_subsample",
		n_jobs=1,
		random_state=42,
	)
	random_forest.fit(X_fit_scaled, y_fit)
	models["Random Forest"] = random_forest
	scores["Random Forest"] = (
		random_forest.predict_proba(X_validation_scaled)[:, 1],
		random_forest.predict_proba(X_test_scaled)[:, 1],
	)

	try:
		from xgboost import XGBClassifier
	except ImportError as error:
		raise RuntimeError("Install xgboost to train the XGBoost model.") from error

	xgboost_model = XGBClassifier(
		n_estimators=estimators,
		max_depth=8,
		learning_rate=0.1,
		subsample=0.8,
		colsample_bytree=0.8,
		scale_pos_weight=class_weight,
		eval_metric="aucpr",
		early_stopping_rounds=30,
		tree_method="hist",
		n_jobs=1,
		random_state=42,
	)
	xgboost_model.fit(
		X_fit_scaled,
		y_fit,
		eval_set=[(X_validation_scaled, y_validation)],
		verbose=False,
	)
	models["XGBoost"] = xgboost_model
	scores["XGBoost"] = (
		xgboost_model.predict_proba(X_validation_scaled)[:, 1],
		xgboost_model.predict_proba(X_test_scaled)[:, 1],
	)

	try:
		from tensorflow import keras
	except ImportError as error:
		raise RuntimeError("Install tensorflow to train the ANN and autoencoder.") from error

	keras.utils.set_random_seed(42)
	ann = keras.Sequential(
		[
			keras.layers.Input(shape=(X_fit_scaled.shape[1],)),
			keras.layers.Dense(64, activation="relu"),
			keras.layers.Dropout(0.2),
			keras.layers.Dense(32, activation="relu"),
			keras.layers.Dense(1, activation="sigmoid"),
		]
	)
	ann.compile(
		optimizer="adam",
		loss="binary_crossentropy",
		metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
	)
	ann.fit(
		X_fit_scaled,
		y_fit,
		epochs=epochs,
		batch_size=2048,
		class_weight={0: 1.0, 1: class_weight},
		validation_data=(X_validation_scaled, y_validation, validation_weights),
		callbacks=[
			keras.callbacks.EarlyStopping(
				monitor="val_pr_auc",
				mode="max",
				patience=3,
				restore_best_weights=True,
			)
		],
		verbose=0,
	)
	models["ANN"] = ann
	scores["ANN"] = (
		ann.predict(X_validation_scaled, batch_size=8192, verbose=0).ravel(),
		ann.predict(X_test_scaled, batch_size=8192, verbose=0).ravel(),
	)

	autoencoder = keras.Sequential(
		[
			keras.layers.Input(shape=(X_fit_scaled.shape[1],)),
			keras.layers.Dense(32, activation="relu"),
			keras.layers.Dense(16, activation="relu"),
			keras.layers.Dense(8, activation="relu"),
			keras.layers.Dense(16, activation="relu"),
			keras.layers.Dense(32, activation="relu"),
			keras.layers.Dense(X_fit_scaled.shape[1]),
		]
	)
	autoencoder.compile(optimizer="adam", loss="mse")
	normal_rows = X_fit_scaled[np.asarray(y_fit == 0)]
	autoencoder.fit(
		normal_rows,
		normal_rows,
		epochs=epochs,
		batch_size=2048,
		validation_split=0.1,
		callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
		verbose=0,
	)
	models["Autoencoder"] = autoencoder
	validation_reconstruction = autoencoder.predict(
		X_validation_scaled, batch_size=8192, verbose=0
	)
	test_reconstruction = autoencoder.predict(
		X_test_scaled, batch_size=8192, verbose=0
	)
	scores["Autoencoder"] = (
		np.mean((X_validation_scaled - validation_reconstruction) ** 2, axis=1),
		np.mean((X_test_scaled - test_reconstruction) ** 2, axis=1),
	)

	print(f"Rows in source file: {rows_in_file:,}")
	if first_rows is None:
		print(f"Rows used (stratified across full file): {len(data):,}")
	else:
		print(f"Rows used (from the start of the file): {len(data):,}")
	print(f"Fraud rows: {int(labels.sum()):,} ({labels.mean():.4%})")
	if first_rows is None:
		print(
			"Source labels: "
			f"{source_class_counts[1]:,} fraud / "
			f"{source_class_counts[0]:,} normal"
		)
	else:
		print(
			"First-row population labels: "
			f"{source_class_counts[1]:,} fraud / "
			f"{source_class_counts[0]:,} normal"
		)
		print(
			"Full CSV labels: "
			f"{full_source_class_counts[1]:,} fraud / "
			f"{full_source_class_counts[0]:,} normal"
		)
	print(
		f"Train rows: {len(X_fit):,}; validation rows: {len(X_validation):,}; "
		f"test rows: {len(X_test):,}"
	)

	model_dir = Path(model_dir)
	model_dir.mkdir(parents=True, exist_ok=True)
	metrics = []
	validation_metrics = []
	thresholds = {}
	threshold_strategies = {}
	validation_model_predictions = []
	test_model_predictions = []
	for name, model in models.items():
		validation_scores, test_scores = scores[name]
		if target_recall is not None:
			threshold = _threshold_for_recall(
				y_validation,
				validation_scores,
				target_recall,
				sample_weight=validation_weights,
			)
			threshold_strategy = (
				f"validation_recall_at_least_{target_recall:g}"
			)
		else:
			threshold = _best_threshold(
				y_validation, validation_scores, sample_weight=validation_weights
			)
			threshold_strategy = "validation_f1"
		thresholds[name] = threshold
		threshold_strategies[name] = threshold_strategy
		decision_predictions = validation_scores >= threshold
		validation_model_predictions.append(decision_predictions)
		validation_row = _evaluate(
			name,
			y_validation,
			validation_scores,
			threshold,
			sample_weight=validation_weights,
			predictions=decision_predictions,
		)
		validation_row["decision_mode"] = "score_threshold"
		validation_row["threshold_strategy"] = threshold_strategy
		validation_metrics.append(validation_row)
		test_predictions = test_scores >= threshold
		test_model_predictions.append(test_predictions)
		row = _evaluate(
			name,
			y_test,
			test_scores,
			threshold,
			sample_weight=test_weights,
			predictions=test_predictions,
		)
		row["decision_mode"] = "score_threshold"
		row["threshold_strategy"] = threshold_strategy
		row["validation_precision"] = validation_row["precision"]
		row["validation_recall"] = validation_row["recall"]
		row["validation_f1_score"] = validation_row["f1_score"]
		row["validation_auc_roc"] = validation_row["auc_roc"]
		row["validation_auc_pr"] = validation_row["auc_pr"]
		metrics.append(row)
		print(
			f"{name}: precision={row['precision']:.4f}, recall={row['recall']:.4f}, "
			f"F1={row['f1_score']:.4f}, ROC-AUC={row['auc_roc']:.4f}, "
			f"PR-AUC={row['auc_pr']:.4f}"
		)

	consensus_metrics = {
		"decision_rule": "majority_vote",
		"models_required": len(models),
		"minimum_votes": 3,
		"target_recall": target_recall,
		"validation": _decision_metrics(
			y_validation,
			(np.column_stack(validation_model_predictions).sum(axis=1) >= 3),
			sample_weight=validation_weights,
		),
		"test": _decision_metrics(
			y_test,
			(np.column_stack(test_model_predictions).sum(axis=1) >= 3),
			sample_weight=test_weights,
		),
	}
	test_consensus = consensus_metrics["test"]
	print(
		"Majority-vote test: "
		f"precision={test_consensus['precision']:.4f}, "
		f"recall={test_consensus['recall']:.4f}, "
		f"F1={test_consensus['f1_score']:.4f}, "
		f"tn={test_consensus['tn']}, fp={test_consensus['fp']}, "
		f"fn={test_consensus['fn']}, tp={test_consensus['tp']}"
	)

	metrics_frame = pd.DataFrame(metrics).sort_values(
		["f1_score", "auc_pr"], ascending=False
	)
	validation_frame = pd.DataFrame(validation_metrics).sort_values(
		["auc_pr", "auc_roc"], ascending=False
	)
	best = validation_frame.iloc[0]
	recommendation = {
		"model": best["model"],
		"selection_metric": "validation_auc_pr",
		"validation_auc_pr": float(best["auc_pr"]),
		"validation_auc_roc": float(best["auc_roc"]),
	}
	print(
		f"\nRecommended by validation PR-AUC: {best['model']} "
		f"(validation PR-AUC={best['auc_pr']:.4f})."
	)

	with tempfile.TemporaryDirectory(prefix=".training-", dir=model_dir) as temporary_dir:
		staging_dir = Path(temporary_dir)
		joblib.dump(scaler, staging_dir / "scaler.pkl")
		joblib.dump(features.columns.tolist(), staging_dir / "feature_names.pkl")
		for name, model in models.items():
			filename = name.lower().replace(" ", "_")
			if name in ("ANN", "Autoencoder"):
				model.save(staging_dir / f"{filename}.keras")
			else:
				joblib.dump(model, staging_dir / f"{filename}.pkl")
			with (staging_dir / f"{filename}.json").open(
				"w", encoding="utf-8"
			) as file:
				json.dump(
						{
							"threshold": thresholds[name],
							"threshold_strategy": threshold_strategies[name],
							"score_kind": name,
							"feature_version": CURRENT_FEATURE_VERSION,
							"feature_set": feature_set,
							"split_strategy": split_strategy,
							"score_sign": score_signs.get(name, 1),
							"decision_mode": "score_threshold",
							"best_iteration": (
								int(model.best_iteration)
								if hasattr(model, "best_iteration")
								else None
							),
						},
					file,
					indent=2,
				)

		metrics_frame.to_csv(staging_dir / "metrics.csv", index=False)
		metrics_frame.to_json(staging_dir / "metrics.json", orient="records", indent=2)
		with (staging_dir / "consensus_metrics.json").open(
			"w", encoding="utf-8"
		) as file:
			json.dump(consensus_metrics, file, indent=2)
		with (staging_dir / "recommendation.json").open(
			"w", encoding="utf-8"
		) as file:
			json.dump(recommendation, file, indent=2)
		_save_evaluation_figures(
			staging_dir,
			y_test,
			scores,
			thresholds,
			models,
			test_weights,
			features.columns,
		)

		if _sha256_file(DATA_PATH) != dataset_sha256:
			raise RuntimeError(
				"Training data changed while models were being trained; "
				"staged artifacts will not be published."
			)

		artifact_paths = {
			**{
				name: f"{name.lower().replace(' ', '_')}"
				+ (".keras" if name in ("ANN", "Autoencoder") else ".pkl")
				for name in models
			},
			"scaler": "scaler.pkl",
			"feature_names": "feature_names.pkl",
		}
		manifest = {
			"manifest_version": 1,
			"trained_at_utc": datetime.now(timezone.utc).isoformat(),
			"dataset": {
				"path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
				"sha256": dataset_sha256,
				"bytes": dataset_stat.st_size,
				"modified_at_utc": datetime.fromtimestamp(
					dataset_stat.st_mtime, timezone.utc
				).isoformat(),
				"rows_used": len(data),
				"rows_in_file": rows_in_file,
				"row_selection": row_selection,
				"labels": _class_counts(labels),
				"source_labels": {
					"normal": source_class_counts[0],
					"fraud": source_class_counts[1],
				},
				"source_scope": (
					f"first_{first_rows}_rows"
					if first_rows is not None
					else "full_file"
				),
				"full_dataset_labels": {
					"normal": full_source_class_counts[0],
					"fraud": full_source_class_counts[1],
				},
			},
			"splits": split_counts,
			"parameters": {
				"rows_requested": (
					f"first_{first_rows}"
					if first_rows is not None
					else "auto"
					if rows is None
					else rows
				),
				"rows_after_memory_cap": requested_rows,
				"available_memory_at_start_bytes": available_memory_at_start,
				"memory_reserve_bytes": MEMORY_RESERVE_BYTES,
				"evaluation_weighting": (
					"temporal_period_and_class_sampling_frequency"
					if split_strategy == "temporal"
					else "prefix_population_no_sampling"
					if first_rows is not None
					else "inverse_class_sampling_frequency"
				),
				"target_recall": target_recall,
				"split_strategy": split_strategy,
				"temporal_boundaries": (
					population_profile["boundaries"]
					if population_profile is not None
					else None
				),
				"feature_set": feature_set,
				"balance_rule_used_for_prediction": False,
				"estimators": estimators,
				"contamination": contamination,
				"maximum_epochs": epochs,
				"split_ratios": {
					name: (
						population_profile["rows"][name] / population_profile["total_rows"]
						if split_strategy == "temporal"
						else ratio
					)
					for name, ratio in (
						("train", 0.8), ("validation", 0.1), ("test", 0.1)
					)
				},
				"random_state": 42,
				"feature_version": CURRENT_FEATURE_VERSION,
				"feature_columns": features.columns.tolist(),
			},
			"software": {
				"python": platform.python_version(),
				"numpy": importlib.metadata.version("numpy"),
				"pandas": importlib.metadata.version("pandas"),
				"scikit_learn": importlib.metadata.version("scikit-learn"),
				"xgboost": importlib.metadata.version("xgboost"),
				"tensorflow": importlib.metadata.version("tensorflow"),
			},
			"source_sha256": {
				"train_models.py": _sha256_file(Path(__file__)),
				"preprocessing.py": _sha256_file(
					PROJECT_ROOT / "src" / "preprocessing.py"
				),
				"predict.py": _sha256_file(PROJECT_ROOT / "src" / "predict.py"),
			},
			"models": {
				name: {
					"file": artifact_paths[name],
					"sha256": _sha256_file(staging_dir / artifact_paths[name]),
					"metadata_file": f"{name.lower().replace(' ', '_')}.json",
					"metadata_sha256": _sha256_file(
						staging_dir / f"{name.lower().replace(' ', '_')}.json"
					),
					"threshold": thresholds[name],
					"threshold_strategy": threshold_strategies[name],
					"score_sign": score_signs.get(name, 1),
					"feature_version": CURRENT_FEATURE_VERSION,
					"feature_set": feature_set,
					"split_strategy": split_strategy,
					"decision_mode": "score_threshold",
					"best_iteration": (
						int(models[name].best_iteration)
						if hasattr(models[name], "best_iteration")
						else None
					),
				}
				for name in models
			},
			"shared_artifacts": {
				name: {
					"file": filename,
					"sha256": _sha256_file(staging_dir / filename),
				}
				for name, filename in (
					("scaler", "scaler.pkl"),
					("feature_names", "feature_names.pkl"),
				)
			},
			"reports": {
				filename: _sha256_file(staging_dir / filename)
				for filename in (
					"metrics.csv",
					"metrics.json",
					"consensus_metrics.json",
					"recommendation.json",
					"precision_recall.png",
					"roc.png",
					"confusion_matrices.png",
					"feature_importance.png",
				)
			},
		}
		with (staging_dir / "training_manifest.json").open(
			"w", encoding="utf-8"
		) as file:
			json.dump(manifest, file, indent=2)

		for staged_file in staging_dir.iterdir():
			staged_file.replace(model_dir / staged_file.name)

	print(
		"Saved model artifacts and comparison metrics in "
		+ str(model_dir).encode("ascii", "backslashreplace").decode("ascii")
		+ "."
	)
	return metrics_frame


def main():
	parser = argparse.ArgumentParser(
		description="Train and evaluate the transaction fraud anomaly detector."
	)
	row_selection = parser.add_mutually_exclusive_group()
	row_selection.add_argument(
		"--rows",
		type=_parse_rows,
		default=None,
		help=(
			"Maximum rows sampled across the full CSV (default: auto-capped "
			"based on available RAM; 'all' is also RAM-capped)."
		),
	)
	row_selection.add_argument(
		"--first-rows",
		type=_parse_positive_rows,
		help="Train on exactly the first N rows of the CSV instead of sampling.",
	)
	parser.add_argument(
		"--estimators",
		type=int,
		default=200,
		help="Number of Isolation Forest trees (default: 200).",
	)
	parser.add_argument(
		"--contamination",
		type=float,
		default=0.0015,
		help="Expected outlier fraction used by Isolation Forest.",
	)
	parser.add_argument(
		"--epochs",
		type=int,
		default=15,
		help="Maximum training epochs for ANN and Autoencoder.",
	)
	parser.add_argument(
		"--model-dir",
		type=Path,
		default=MODEL_DIR,
		help="Directory for trained models and metrics.",
	)
	parser.add_argument(
		"--split-strategy",
		choices=("temporal", "stratified"),
		default="temporal",
		help="Keep later PaySim steps out of training (default) or use stratified random splits.",
	)
	parser.add_argument(
		"--feature-set",
		choices=FEATURE_SETS,
		default="full",
		help="Use pre-transaction fields or include post-transaction balances (default).",
	)
	parser.add_argument(
		"--target-recall",
		type=float,
		help=(
			"Choose score thresholds to meet at least this validation recall "
			"for score-based models; can increase false positives."
		),
	)
	args = parser.parse_args()
	train_model(
		args.rows,
		args.estimators,
		args.contamination,
		args.epochs,
		args.model_dir,
		first_rows=args.first_rows,
		target_recall=args.target_recall,
		split_strategy=args.split_strategy,
		feature_set=args.feature_set,
	)


if __name__ == "__main__":
	main()
