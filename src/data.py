from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


TARGET_ACTIONS = [
    "sub_car_claim_click",
    "sub_car_claim_submit_click",
    "sub_open_dialog_click",
    "sub_custom_question_submit_click",
    "sub_call_number_click",
    "sub_callback_submit_click",
    "sub_submit_success",
    "sub_car_request_submit_click",
]

RAW_FEATURES = [
    "visit_date",
    "visit_time",
    "visit_number",
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_adcontent",
    "utm_keyword",
    "device_category",
    "device_os",
    "device_brand",
    "device_model",
    "device_screen_resolution",
    "device_browser",
    "geo_country",
    "geo_city",
]

CATEGORICAL_FEATURES = [
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_adcontent",
    "utm_keyword",
    "device_category",
    "device_os",
    "device_brand",
    "device_model",
    "device_browser",
    "geo_country",
    "geo_city",
    "visit_weekday",
]

NUMERIC_FEATURES = [
    "visit_number",
    "visit_hour",
    "visit_month",
    "screen_width",
    "screen_height",
    "screen_ratio",
    "is_organic",
    "is_paid",
    "is_mobile",
    "is_desktop",
    "is_russia",
    "is_moscow",
    "is_spb",
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
ORGANIC_MEDIUMS = {"organic", "referral", "(none)"}


def load_sessions(path: str | Path = "ga_sessions.csv") -> pd.DataFrame:
    """Load visit-level data with stable dtypes."""
    dtype = {
        "session_id": "string",
        "client_id": "string",
        "visit_date": "string",
        "visit_time": "string",
        "visit_number": "Int64",
        "utm_source": "string",
        "utm_medium": "string",
        "utm_campaign": "string",
        "utm_adcontent": "string",
        "utm_keyword": "string",
        "device_category": "string",
        "device_os": "string",
        "device_brand": "string",
        "device_model": "string",
        "device_screen_resolution": "string",
        "device_browser": "string",
        "geo_country": "string",
        "geo_city": "string",
    }
    return pd.read_csv(path, dtype=dtype)


def build_target_sessions(
    hits_path: str | Path = "ga_hits.csv",
    target_actions: Iterable[str] = TARGET_ACTIONS,
    chunksize: int = 1_000_000,
) -> set[str]:
    """Return session ids where at least one target action happened."""
    target_actions = set(target_actions)
    target_sessions: set[str] = set()

    # ga_hits большой, поэтому читаю только нужные столбцы и обрабатываю файл частями.
    for chunk in pd.read_csv(
        hits_path,
        usecols=["session_id", "event_action"],
        dtype={"session_id": "string", "event_action": "string"},
        chunksize=chunksize,
    ):
        mask = chunk["event_action"].isin(target_actions)
        if mask.any():
            target_sessions.update(chunk.loc[mask, "session_id"].dropna().astype(str))

    return target_sessions


def attach_target(sessions: pd.DataFrame, target_sessions: set[str]) -> pd.DataFrame:
    """Add binary target to sessions without changing the input dataframe."""
    result = sessions.copy()
    result["target"] = result["session_id"].astype(str).isin(target_sessions).astype("int8")
    return result


def load_dataset(
    sessions_path: str | Path = "ga_sessions.csv",
    hits_path: str | Path = "ga_hits.csv",
    chunksize: int = 1_000_000,
) -> pd.DataFrame:
    sessions = load_sessions(sessions_path)
    target_sessions = build_target_sessions(hits_path, chunksize=chunksize)
    return attach_target(sessions, target_sessions)


def parse_screen_resolution(series: pd.Series) -> pd.DataFrame:
    # Разрешение экрана иногда отсутствует или записано не в формате 360x720.
    values = series.fillna("0x0").astype(str).str.lower().str.extract(r"(\d+)\s*x\s*(\d+)")
    width = pd.to_numeric(values[0], errors="coerce").fillna(0).astype(float)
    height = pd.to_numeric(values[1], errors="coerce").fillna(0).astype(float)
    ratio = np.divide(width, height, out=np.zeros_like(width, dtype=float), where=height != 0)
    return pd.DataFrame(
        {
            "screen_width": width,
            "screen_height": height,
            "screen_ratio": ratio,
        },
        index=series.index,
    )


class SessionFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create stable visit-level features and group rare categories."""

    def __init__(self, min_category_frequency: int = 1_000):
        self.min_category_frequency = min_category_frequency
        self.frequent_categories_: dict[str, set[str]] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "SessionFeatureEngineer":
        features = self._base_transform(X)
        self.frequent_categories_ = {}
        for column in CATEGORICAL_FEATURES:
            counts = features[column].value_counts(dropna=False)
            frequent = counts[counts >= self.min_category_frequency].index.astype(str)
            self.frequent_categories_[column] = set(frequent)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        features = self._base_transform(X)
        for column in CATEGORICAL_FEATURES:
            known = self.frequent_categories_.get(column, set())
            values = features[column].astype(str)
            features[column] = values.where(values.isin(known), "other")
        return features[MODEL_FEATURES]

    def _base_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # API может получить не все необязательные поля, поэтому добавляю пропущенные колонки.
        for column in RAW_FEATURES:
            if column not in df.columns:
                df[column] = pd.NA

        # Время визита превращаю в несколько простых признаков для модели.
        visit_datetime = pd.to_datetime(
            df["visit_date"].fillna("") + " " + df["visit_time"].fillna(""),
            errors="coerce",
        )
        df["visit_hour"] = visit_datetime.dt.hour.fillna(-1).astype(float)
        df["visit_month"] = visit_datetime.dt.month.fillna(-1).astype(float)
        df["visit_weekday"] = visit_datetime.dt.day_name().fillna("unknown")

        screen = parse_screen_resolution(df["device_screen_resolution"])
        df = pd.concat([df, screen], axis=1)

        utm_medium = df["utm_medium"].fillna("unknown").astype(str)
        device_category = df["device_category"].fillna("unknown").astype(str)
        geo_country = df["geo_country"].fillna("unknown").astype(str)
        geo_city = df["geo_city"].fillna("unknown").astype(str)

        # Эти бинарные признаки нужны, чтобы модель явно видела важные бизнес-сегменты.
        df["is_organic"] = utm_medium.isin(ORGANIC_MEDIUMS).astype(int)
        df["is_paid"] = (1 - df["is_organic"]).astype(int)
        df["is_mobile"] = (device_category == "mobile").astype(int)
        df["is_desktop"] = (device_category == "desktop").astype(int)
        df["is_russia"] = (geo_country == "Russia").astype(int)
        df["is_moscow"] = (geo_city == "Moscow").astype(int)
        df["is_spb"] = (geo_city == "Saint Petersburg").astype(int)

        df["visit_number"] = pd.to_numeric(df["visit_number"], errors="coerce").fillna(0).astype(float)

        for column in CATEGORICAL_FEATURES:
            df[column] = df[column].fillna("unknown").astype(str)

        for column in NUMERIC_FEATURES:
            df[column] = pd.to_numeric(df[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)

        return df


def get_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return raw columns expected by the sklearn pipelines."""
    result = df.copy()
    for column in RAW_FEATURES:
        if column not in result.columns:
            result[column] = pd.NA
    return result[RAW_FEATURES]
