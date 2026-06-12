import pandas as pd
from house_price_prediction.data import preprocess_data


def test_preprocess_data_removes_missing_values() -> None:
    df = pd.DataFrame({"feature": [1, None, 3], "price": [100, 200, 300]})
    result = preprocess_data(df)

    assert result.shape[0] == 2
    assert result.isna().sum().sum() == 0
