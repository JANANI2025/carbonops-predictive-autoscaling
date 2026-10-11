from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request, redirect, url_for

from src.modeling import load_metrics
from src.carbon_policy import recommend

bp = Blueprint("main", __name__)
PREDICTION_COLUMNS = (
    "timestamp", "target", "series_id", "xgboost_prediction",
    "last_value_prediction", "seasonal_naive_prediction",
)


def _artifacts() -> Path:
    return Path(current_app.config["ARTIFACT_DIR"])


def _predictions() -> Path:
    return Path(current_app.config["PREDICTION_DIR"])


def _channel(value) -> int:
    try:
        channel = int(value)
    except (TypeError, ValueError):
        raise ValueError("channel must be 0 (CPU) or 1 (memory)")
    if channel not in (0, 1):
        raise ValueError("channel must be 0 (CPU) or 1 (memory)")
    return channel


def _feature_importance():
    result = {}
    for channel in (0, 1):
        path = _artifacts() / f"target_channel_{channel}_feature_importance.csv"
        if path.exists():
            try:
                result[str(channel)] = pd.read_csv(path).head(8).to_dict(orient="records")
            except (OSError, ValueError, pd.errors.ParserError):
                result[str(channel)] = []
        else:
            result[str(channel)] = []
    return result


@bp.get("/")
def index():
    return render_template("overview.html", metrics=load_metrics(_artifacts()))


@bp.get("/forecasting")
def forecasting():
    return render_template(
        "forecasting.html",
        metrics=load_metrics(_artifacts()),
        importance=_feature_importance(),
    )


@bp.get("/about")
def about():
    return render_template("about.html", metrics=load_metrics(_artifacts()))


@bp.get("/policy")
def policy():
    return render_template(
        "policy.html",
        metrics=load_metrics(_artifacts())
    )


@bp.get("/methodology")
def methodology():
    return redirect(url_for("main.about"))


@bp.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "CarbonOps"})


@bp.get("/api/metrics")
def metrics_api():
    metrics = load_metrics(_artifacts())
    if not metrics:
        return jsonify({"error": "No saved evaluation metrics were found."}), 404
    return jsonify(metrics)


@bp.get("/api/prediction-series")
def prediction_series_api():
    """Return series choices and per-series metrics without loading large prediction CSVs."""
    try:
        channel = _channel(request.args.get("channel", "0"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    path = _artifacts() / f"target_channel_{channel}_per_series_metrics.csv"
    if not path.is_file():
        return jsonify({"error": f"Per-series metrics not found: {path}"}), 404

    query = (request.args.get("q") or "").strip().lower()
    try:
        limit = min(max(int(request.args.get("limit", 100)), 1), 500)
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        return jsonify({"error": "limit and offset must be integers"}), 400

    items = []
    total = 0
    try:
        # This file is small (one row per series); unlike prediction CSVs, it is safe to load.
        frame = pd.read_csv(path)
        if "series_id" not in frame.columns:
            return jsonify({"error": "Per-series metrics file has no series_id column."}), 500
        if query:
            frame = frame[frame["series_id"].astype(str).str.lower().str.contains(query, regex=False)]
        total = int(len(frame))
        frame = frame.iloc[offset:offset + limit]
        for row in frame.to_dict(orient="records"):
            items.append({
                key: (None if pd.isna(value) else value.item() if hasattr(value, "item") else value)
                for key, value in row.items()
            })
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        return jsonify({"error": f"Unable to read series metrics: {exc}"}), 500
    return jsonify({"channel": channel, "total": total, "offset": offset, "limit": limit, "items": items})


@bp.get("/api/predictions")
def predictions_api():
    """Stream the CSV until the requested contiguous series is read; never load the 1GB file at once.

    The training pipeline concatenates test partitions series-by-series, so rows for each series
    are contiguous. Pagination intentionally rescans from the start, trading some latency for
    bounded memory and avoiding a multi-gigabyte database/index on a low-disk machine.
    """
    try:
        channel = _channel(request.args.get("channel", "0"))
        series_id = str(request.args.get("series_id", "")).strip()
        offset = max(int(request.args.get("offset", 0)), 0)
        limit = min(max(int(request.args.get("limit", 100)), 1), 500)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if not series_id:
        return jsonify({"error": "series_id is required"}), 400

    path = _predictions() / f"target_channel_{channel}_test_predictions.csv"
    if not path.is_file():
        return jsonify({"error": f"Prediction CSV not found: {path}. Set PREDICTION_DIR in .env."}), 404

    rows = []
    found = False
    seen_for_series = 0
    has_more = False
    try:
        # csv.DictReader streams records; memory use is proportional to the requested page.
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = [column for column in PREDICTION_COLUMNS if column not in (reader.fieldnames or [])]
            if missing:
                return jsonify({"error": f"Prediction CSV is missing columns: {', '.join(missing)}"}), 500
            for raw in reader:
                row_series = str(raw.get("series_id", "")).strip()
                if row_series == series_id:
                    found = True
                    if seen_for_series >= offset:
                        if len(rows) >= limit:
                            has_more = True
                            break
                        rows.append({
                            "timestamp": raw["timestamp"],
                            "target": float(raw["target"]),
                            "series_id": row_series,
                            "xgboost_prediction": float(raw["xgboost_prediction"]),
                            "last_value_prediction": float(raw["last_value_prediction"]),
                            "seasonal_naive_prediction": float(raw["seasonal_naive_prediction"]),
                        })
                    seen_for_series += 1
                elif found:
                    # Series blocks are contiguous in CSVs generated by this training pipeline.
                    break
    except (OSError, UnicodeError, ValueError, csv.Error) as exc:
        return jsonify({"error": f"Unable to stream prediction CSV: {exc}"}), 500

    if not found:
        return jsonify({"error": f"Series {series_id} was not found in channel {channel} prediction data."}), 404
    return jsonify({
        "channel": channel, "series_id": series_id, "offset": offset,
        "limit": limit, "rows": rows, "has_more": has_more,
        "note": "Saved held-out test predictions; not a fresh forecast. Actual values are shown for evaluation.",
    })


@bp.post("/api/recommend")
def policy_api():
    data = request.get_json(silent=True) or {}
    try:
        carbon_aware = bool(data.get("carbon_aware", True))
        shiftable = bool(data.get("shiftable", False))
        max_delay = float(data.get("max_delay_minutes", 0))
        if max_delay < 0:
            raise ValueError("max_delay_minutes must be non-negative.")
        # A cleaner alternative is considered only when carbon-aware mode is enabled
        # and the workload is declared shiftable with a positive delay allowance.
        can_shift = carbon_aware and shiftable and max_delay > 0
        current_intensity = float(data.get("carbon_intensity", 400))
        alternative_intensity = float(data.get("alternative_intensity", 250))
        result = recommend(
            predicted_demand=float(data.get("predicted_demand", 60)),
            current_capacity=float(data.get("current_capacity", 100)),
            demand_to_capacity_scale=float(data.get("demand_to_capacity_scale", 1)),
            carbon_intensity_g_per_kwh=current_intensity,
            alternative_intensity_g_per_kwh=alternative_intensity if can_shift else current_intensity,
            energy_kwh_per_capacity_unit=float(data.get("energy_per_unit", .01)),
            headroom=float(data.get("headroom", .2)),
            sla_limit=float(data.get("sla_limit", .85)),
            target_utilization=float(data.get("target_utilization", .8)),
            shiftable=can_shift,
        )
        result["carbon_aware_enabled"] = carbon_aware
        result["workload_shift_applied"] = can_shift
        result["max_delay_minutes"] = max_delay
        result["assumptions"] += (
            " Carbon-aware switching is only a scenario calculation; no region or time window is "
            "queried, and no workload is actually moved."
        )
        return jsonify(result)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
