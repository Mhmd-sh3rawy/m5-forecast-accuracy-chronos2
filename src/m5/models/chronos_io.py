from __future__ import annotations

from typing import Any

import pandas as pd
import polars as pl


def to_chronos_df(df: pl.DataFrame, cat_cols: tuple[str, ...] = ("event_name_1", "event_type_1")) -> pd.DataFrame:
    """Convert a Polars batch frame to pandas at the Chronos boundary."""
    pdf = df.to_pandas()
    pdf["series_id"] = pdf["series_id"].astype(str)
    pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
    for col in cat_cols:
        if col in pdf.columns:
            pdf[col] = pdf[col].astype("category")
    return pdf


def df_to_prepared_inputs(
    df: pl.DataFrame,
    covariates: list[str],
    prediction_length: int,
) -> list[Any]:
    """Build Chronos-2 PreparedInput records using chronos.chronos2.preprocess.from_data_frame."""
    from chronos.chronos2.preprocess import from_data_frame

    pdf = to_chronos_df(df)
    return from_data_frame(
        df=pdf,
        target_columns=["target"],
        prediction_length=prediction_length,
        known_covariates_names=covariates,
        id_column="series_id",
        timestamp_column="timestamp",
        use_target_encoding=True,
        validate_inputs=True,
    )
