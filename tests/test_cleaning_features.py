import numpy as np
import pandas as pd
import pytest

from freight_rate.cleaning import LabelOutlierFilter, clean_features
from freight_rate.features import MODEL_FEATURES, FeatureBuilder, haversine_miles


def test_negative_weight_is_sign_corrected_and_flagged(train_df):
    df = train_df.head(3).copy()
    df.loc[df.index[0], "weight"] = -30_000
    out = clean_features(df)
    assert out["weight"].iloc[0] == 30_000
    assert out["weight_was_negative"].tolist() == [1, 0, 0]


def test_weight_cap_and_missing_flags(train_df):
    df = train_df.head(3).copy()
    df.loc[df.index[0], "weight"] = 47_500
    df.loc[df.index[1], "weight"] = np.nan
    out = clean_features(df)
    assert out["weight_is_capped"].tolist() == [1, 0, 0]
    assert out["weight_was_missing"].tolist() == [0, 1, 0]


def test_clean_features_does_not_mutate_input(train_df):
    df = train_df.head(5).copy()
    df.loc[df.index[0], "weight"] = -1000
    before = df.copy()
    clean_features(df)
    pd.testing.assert_frame_equal(df, before)


def test_outlier_filter_flags_corrupted_labels_only(train_df):
    df = train_df.copy()
    df.loc[df.index[:5], "posted_rate"] *= 4   # corrupted high
    df.loc[df.index[5:10], "posted_rate"] *= 0.25  # corrupted low
    flags = LabelOutlierFilter().fit(df).is_outlier(df)
    assert flags.iloc[:10].all()
    assert flags.iloc[10:].sum() == 0


def test_haversine_known_distance():
    # New York -> Los Angeles great-circle ~ 2,445 miles
    d = haversine_miles(40.7128, -74.0060, 34.0522, -118.2437)
    assert d == pytest.approx(2445, abs=10)


def test_feature_matrix_shape_and_no_city_names(train_df, market):
    x = FeatureBuilder().fit(train_df).transform(train_df, market)
    assert list(x.columns) == MODEL_FEATURES
    assert "pickup" not in x and "delivery" not in x
    assert x.drop(columns="equipment").isna().sum().sum() == 0


def test_missing_market_index_filled_from_daily_mean(train_df, market):
    df = train_df.head(20).copy()
    df.loc[df.index[0], "market_index"] = np.nan
    x = FeatureBuilder().fit(train_df).transform(df, market)
    assert x["market_index"].iloc[0] == pytest.approx(x["market_index_day"].iloc[0])
    assert x["market_index_was_missing"].iloc[0] == 1


def test_unseen_city_is_handled_by_coordinates(train_df, market):
    df = train_df.head(5).copy()
    df["pickup"] = "Neverland"
    x = FeatureBuilder().fit(train_df).transform(df, market)
    assert len(x) == 5 and x["pickup_lat"].notna().all()
