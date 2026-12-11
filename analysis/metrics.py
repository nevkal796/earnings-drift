import pandas as pd


def one_row_per_filing(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first transcript of each filing.

    Re-running ingestion used to store the same filing text again, which
    counted a filing more than once and made p-values look stronger.
    """
    return df.drop_duplicates(subset="filing_id", keep="first").reset_index(drop=True)


def directional_hit_rate(feature: pd.Series, returns: pd.Series, correlation: float) -> float:
    """Percent of filings where the signal pointed the right way.

    With a positive correlation an above-median feature means "up". With a
    negative correlation it means "down".
    """
    if len(feature) == 0:
        return 0.0
    above = feature > feature.median()
    predicts_up = above if correlation >= 0 else ~above
    return float((predicts_up == (returns > 0)).mean() * 100)
