import pandas as pd

from analysis.metrics import directional_hit_rate, one_row_per_filing


def test_duplicate_transcripts_count_once():
    df = pd.DataFrame({"filing_id": [1, 1, 2], "value": [10, 10, 20]})
    assert one_row_per_filing(df)["value"].tolist() == [10, 20]


def test_negative_signal_is_scored_in_its_own_direction():
    feature = pd.Series([1, 2, 3, 4])
    returns = pd.Series([0.05, 0.02, -0.01, -0.04])  # more of the feature, lower return
    assert directional_hit_rate(feature, returns, correlation=-1.0) == 100.0


def test_positive_signal():
    feature = pd.Series([1, 2, 3, 4])
    returns = pd.Series([-0.04, -0.01, 0.02, 0.05])
    assert directional_hit_rate(feature, returns, correlation=1.0) == 100.0
