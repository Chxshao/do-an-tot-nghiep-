import numpy as np
import pandas as pd


TRANSACTION_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
NUMERIC_FEATURES = (
	"amount",
	"oldbalanceOrg",
	"newbalanceOrig",
	"oldbalanceDest",
	"newbalanceDest",
	"errorBalanceOrig",
	"errorBalanceDest",
	"orig_diff",
	"dest_diff",
)
FEATURE_COLUMNS = NUMERIC_FEATURES + tuple(
	f"type_{transaction_type}" for transaction_type in TRANSACTION_TYPES
)
PRE_TRANSACTION_NUMERIC_FEATURES = (
	"amount",
	"oldbalanceOrg",
	"oldbalanceDest",
)
PRE_TRANSACTION_FEATURE_COLUMNS = PRE_TRANSACTION_NUMERIC_FEATURES + tuple(
	f"type_{transaction_type}" for transaction_type in TRANSACTION_TYPES
)
BALANCE_RULE_FEATURE = "origin_exact_debit"
FEATURE_COLUMNS_V3 = FEATURE_COLUMNS + (BALANCE_RULE_FEATURE,)
CURRENT_FEATURE_VERSION = 5
FEATURE_SETS = ("pre", "full")
PRE_TRANSACTION_REQUIRED_COLUMNS = (
	"type",
	"amount",
	"oldbalanceOrg",
	"oldbalanceDest",
)
REQUIRED_COLUMNS = (
	"type",
	"amount",
	"oldbalanceOrg",
	"newbalanceOrig",
	"oldbalanceDest",
	"newbalanceDest",
)


def required_input_columns(feature_set="full"):
	if feature_set not in FEATURE_SETS:
		raise ValueError(f"Unsupported feature set: {feature_set}")
	return (
		PRE_TRANSACTION_REQUIRED_COLUMNS
		if feature_set == "pre"
		else REQUIRED_COLUMNS
	)


def prepare_features(transactions, feature_version=1, feature_set="full"):
	if feature_set not in FEATURE_SETS:
		raise ValueError(f"Unsupported feature set: {feature_set}")
	required_columns = required_input_columns(feature_set)
	missing_columns = [
		column for column in required_columns if column not in transactions.columns
	]
	if missing_columns:
		raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

	null_columns = transactions.loc[:, required_columns].columns[
		transactions.loc[:, required_columns].isna().any()
	].tolist()
	if null_columns:
		raise ValueError(f"Required columns contain missing values: {', '.join(null_columns)}")

	unknown_types = sorted(set(transactions["type"].dropna()) - set(TRANSACTION_TYPES))
	if unknown_types:
		raise ValueError(f"Unsupported transaction types: {', '.join(unknown_types)}")

	features = transactions.loc[:, required_columns].copy()
	numeric_columns = required_columns[1:]
	features.loc[:, numeric_columns] = features.loc[:, numeric_columns].apply(
		pd.to_numeric, errors="raise"
	)
	if not np.isfinite(features.loc[:, numeric_columns].to_numpy(dtype=float)).all():
		raise ValueError("Numeric transaction features must contain only finite values.")
	if feature_version not in (1, 2, 3, 4, CURRENT_FEATURE_VERSION):
		raise ValueError(f"Unsupported feature version: {feature_version}")
	if feature_set == "pre" and feature_version != CURRENT_FEATURE_VERSION:
		raise ValueError("The pre-transaction feature set requires feature version 5.")

	if feature_set == "full":
		features["errorBalanceOrig"] = (
			features["newbalanceOrig"] + features["amount"] - features["oldbalanceOrg"]
		)
		features["errorBalanceDest"] = (
			features["oldbalanceDest"] + features["amount"] - features["newbalanceDest"]
		)
		features["orig_diff"] = features["oldbalanceOrg"] - features["newbalanceOrig"]
		features["dest_diff"] = features["newbalanceDest"] - features["oldbalanceDest"]

	for transaction_type in TRANSACTION_TYPES:
		features[f"type_{transaction_type}"] = (
			features["type"] == transaction_type
		).astype("int8")

	if feature_version == 3:
		features[BALANCE_RULE_FEATURE] = (
			(features["oldbalanceOrg"] == features["amount"])
			& (features["newbalanceOrig"] == 0)
		).astype("int8")

	if feature_version == 3:
		feature_columns = FEATURE_COLUMNS_V3
	elif feature_version == CURRENT_FEATURE_VERSION and feature_set == "pre":
		feature_columns = PRE_TRANSACTION_FEATURE_COLUMNS
	else:
		feature_columns = FEATURE_COLUMNS
	prepared = features.loc[:, feature_columns].copy()
	if feature_version in (2, 3, 4, CURRENT_FEATURE_VERSION):
		# CSV/XLSX may infer integer dtypes for whole-number amounts. Cast before
		# assigning log-transformed floats so current pandas versions accept them.
		prepared = prepared.astype(np.float64)
		balance_columns = (
			PRE_TRANSACTION_NUMERIC_FEATURES
			if feature_set == "pre" and feature_version == CURRENT_FEATURE_VERSION
			else NUMERIC_FEATURES[:5]
		)
		if (prepared.loc[:, balance_columns] < 0).any().any():
			raise ValueError("Amount and balance values must be non-negative.")
		prepared.loc[:, balance_columns] = np.log1p(
			prepared.loc[:, balance_columns]
		)
		signed_columns = [
			column
			for column in prepared.columns
			if column in NUMERIC_FEATURES and column not in balance_columns
		]
		if signed_columns:
			signed_values = prepared.loc[:, signed_columns].to_numpy(dtype=np.float64)
			prepared.loc[:, signed_columns] = np.sign(signed_values) * np.log1p(
				np.abs(signed_values)
			)
		prepared = prepared.astype(np.float32)
	else:
		prepared = prepared.astype(float)
	if not np.isfinite(prepared.to_numpy(dtype=np.float64)).all():
		raise ValueError("Prepared features must contain only finite values.")
	return prepared
