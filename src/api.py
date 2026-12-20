import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.predict import (
	MODEL_FILES,
	available_models,
	consensus_from_results,
	load_model_artifact,
	model_dir_for_feature_set,
	predict_model_transactions,
	predict_transaction_with_all_models,
)
from src.preprocessing import FEATURE_SETS, required_input_columns

FeatureSet = Literal["pre", "full"]


class TransactionInput(BaseModel):
	model_config = ConfigDict(populate_by_name=True)

	type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
	amount: float = Field(ge=0)
	oldbalance_org: float = Field(alias="oldbalanceOrg", ge=0)
	oldbalance_dest: float = Field(alias="oldbalanceDest", ge=0)
	newbalance_orig: Optional[float] = Field(default=None, alias="newbalanceOrig", ge=0)
	newbalance_dest: Optional[float] = Field(default=None, alias="newbalanceDest", ge=0)

	@field_validator(
		"amount",
		"oldbalance_org",
		"oldbalance_dest",
	)
	@classmethod
	def require_finite_values(cls, value: float) -> float:
		if not np.isfinite(value):
			raise ValueError("Transaction values must be finite numbers.")
		return value

	@field_validator("newbalance_orig", "newbalance_dest")
	@classmethod
	def require_optional_finite_values(cls, value: Optional[float]) -> Optional[float]:
		if value is not None and not np.isfinite(value):
			raise ValueError("Transaction values must be finite numbers.")
		return value


class PredictionRequest(BaseModel):
	model_name: str
	feature_set: FeatureSet = "full"
	transaction: TransactionInput


class ConsensusPredictionRequest(BaseModel):
	feature_set: FeatureSet = "full"
	transaction: TransactionInput


app = FastAPI(
	title="Fraud Detection API",
	description="Inference API for the trained transaction-fraud detection models.",
	version="1.0.0",
)

configured_origins = [
	origin.strip()
	for origin in os.getenv("FRAUD_CORS_ORIGINS", "").split(",")
	if origin.strip()
]
app.add_middleware(
	CORSMiddleware,
	allow_origins=configured_origins,
	allow_origin_regex=(
		None
		if configured_origins
		else r"https?://(?:localhost|127(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|10(?:\.\d{1,3}){3}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})(?::\d+)?"
	),
	allow_methods=["GET", "POST"],
	allow_headers=["Content-Type"],
)


@lru_cache(maxsize=len(MODEL_FILES) * len(FEATURE_SETS))
def _cached_model_artifact(model_name: str, feature_set: str) -> dict:
	return load_model_artifact(model_name, model_dir_for_feature_set(feature_set))


def _validated_transaction(transaction: TransactionInput, feature_set: str) -> pd.DataFrame:
	values = transaction.model_dump(by_alias=True, exclude_none=True)
	missing = [
		column for column in required_input_columns(feature_set)
		if column not in values
	]
	if missing:
		raise HTTPException(
			status_code=422,
			detail=(
				f"Feature set '{feature_set}' requires: "
			+ ", ".join(required_input_columns(feature_set))
			),
		)
	return pd.DataFrame([values])


def _load_bundle(feature_set: str) -> dict:
	model_dir = model_dir_for_feature_set(feature_set)
	model_names = available_models(model_dir)
	missing_models = [name for name in MODEL_FILES if name not in model_names]
	if missing_models:
		raise HTTPException(
			status_code=503,
			detail=(
				f"The '{feature_set}' model bundle is incomplete. Missing: "
				+ ", ".join(missing_models)
			),
		)
	return {
		name: _cached_model_artifact(name, feature_set)
		for name in MODEL_FILES
	}


@app.get("/api/health")
def health():
	mode_status = {
		feature_set: len(available_models(model_dir_for_feature_set(feature_set)))
		for feature_set in FEATURE_SETS
	}
	all_models_available = all(count == len(MODEL_FILES) for count in mode_status.values())
	return {
		"status": "ok" if all_models_available else "incomplete_models",
		"models_available": mode_status.get("full", 0),
		"feature_sets": {
			name: {"models_available": count, "ready": count == len(MODEL_FILES)}
			for name, count in mode_status.items()
		},
	}


@app.get("/api/models")
def list_models(feature_set: FeatureSet = "full"):
	model_dir = model_dir_for_feature_set(feature_set)
	models = available_models(model_dir)
	recommendation_path = model_dir / "recommendation.json"
	recommended_model = None
	if recommendation_path.is_file():
		with recommendation_path.open(encoding="utf-8") as file:
			recommended_model = json.load(file).get("model")

	return {
		"feature_set": feature_set,
		"models": [
			{
				"name": name,
				"recommended": name == recommended_model,
				"score_kind": (
					"Anomaly score"
					if name in ("Isolation Forest", "Autoencoder")
					else "Model score"
				),
				"decision_mode": (
					"score_threshold"
				),
			}
			for name in models
		]
	}


@app.get("/api/metrics")
def get_metrics(feature_set: FeatureSet = "full"):
	model_dir = model_dir_for_feature_set(feature_set)
	metrics_path = model_dir / "metrics.csv"
	if not metrics_path.is_file():
		return {"feature_set": feature_set, "metrics": []}
	metrics = pd.read_csv(metrics_path)
	metrics = metrics.replace({np.nan: None})
	records = metrics.to_dict(orient="records")
	recommendation_path = model_dir / "recommendation.json"
	if recommendation_path.is_file():
		with recommendation_path.open(encoding="utf-8") as file:
			recommendation = json.load(file)
		for record in records:
			if record["model"] == recommendation.get("model"):
				record["validation_auc_pr"] = recommendation.get(
					"validation_auc_pr"
				)
				record["validation_auc_roc"] = recommendation.get(
					"validation_auc_roc"
				)
				break
	return {"feature_set": feature_set, "metrics": records}


@app.post("/api/predict")
def predict(request: PredictionRequest):
	model_dir = model_dir_for_feature_set(request.feature_set)
	if request.model_name not in available_models(model_dir):
		raise HTTPException(
			status_code=404,
			detail=(
				f"Model is not available for feature set '{request.feature_set}': "
				f"{request.model_name}"
			),
		)
	try:
		artifact = _cached_model_artifact(request.model_name, request.feature_set)
		transaction = _validated_transaction(request.transaction, request.feature_set)
		result = predict_model_transactions(transaction, artifact).iloc[0]
	except (FileNotFoundError, ValueError) as error:
		raise HTTPException(status_code=503, detail=str(error)) from error

	score_kind = (
		"Reconstruction error"
		if request.model_name == "Autoencoder"
		else "Anomaly score"
		if request.model_name == "Isolation Forest"
		else "Model score"
	)
	return {
		"model_name": request.model_name,
		"feature_set": request.feature_set,
		"is_suspicious": bool(result["is_suspicious"]),
		"model_score_suspicious": bool(result["model_score_suspicious"]),
		"rule_match": bool(result["rule_match"]),
		"decision_source": str(result["decision_source"]),
		"score": float(result["score"]),
		"threshold": float(artifact["threshold"]),
		"decision_mode": artifact["decision_mode"],
		"score_kind": score_kind,
		"is_probability": request.model_name
		not in ("Isolation Forest", "Autoencoder"),
	}


@app.post("/api/predict-all")
def predict_all(request: ConsensusPredictionRequest):
	try:
		artifacts = _load_bundle(request.feature_set)
		transaction = _validated_transaction(request.transaction, request.feature_set)
		results = predict_transaction_with_all_models(transaction, artifacts)
	except HTTPException:
		raise
	except (FileNotFoundError, ValueError) as error:
		raise HTTPException(status_code=503, detail=str(error)) from error

	consensus = consensus_from_results(results)
	return {
		"feature_set": request.feature_set,
		"is_suspicious": consensus["is_suspicious"],
		"conclusion": (
			"majority_risk"
			if consensus["is_suspicious"]
			else "insufficient_consensus"
		),
		"flagged_count": consensus["flagged_count"],
		"total_models": consensus["total_models"],
		"minimum_votes": consensus["minimum_votes"],
		"results": results,
	}


@app.get("/", include_in_schema=False)
def api_home():
	return {"message": "Fraud Detection API is running.", "docs": "/docs"}
