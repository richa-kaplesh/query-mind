import pandas as pd
from core.utils.data_cleaning import strip_stray_quotes


def test_quoted_numbers_become_numeric():
    df = pd.DataFrame({"cls": ["'1'", "'2'", "'3'"]})
    out = strip_stray_quotes(df)
    assert pd.api.types.is_numeric_dtype(out["cls"])
    assert out["cls"].tolist() == [1, 2, 3]


def test_quoted_text_is_stripped_but_stays_text():
    df = pd.DataFrame({"name": ["'alice'", '"bob"']})
    out = strip_stray_quotes(df)
    assert out["name"].tolist() == ["alice", "bob"]


def test_mixed_numbers_and_text_stay_text():
    df = pd.DataFrame({"code": ["'1'", "x"]})
    out = strip_stray_quotes(df)
    assert out["code"].tolist() == ["1", "x"]


def test_real_numeric_columns_are_left_alone():
    df = pd.DataFrame({"age": [10, 20, 30]})
    out = strip_stray_quotes(df)
    assert out["age"].tolist() == [10, 20, 30]

def test_boolean_column_with_missing_values_does_not_crash():
    df = pd.DataFrame({"flag": [True, None, False], "name": ["'a'", "b", None]})
    out = strip_stray_quotes(df)
    assert out["flag"].tolist()[0] is True
    assert out["flag"].tolist()[2] is False
    assert out["name"].tolist()[:2] == ["a", "b"]


def test_csv_with_boolean_gaps_loads(tmp_path):
    from core.utils.csv_loader import load_csv
    path = tmp_path / "flags.csv"
    path.write_text("id,flag\n1,True\n2,\n3,False\n")
    assert load_csv(str(path))["id"].tolist() == [1, 2, 3]
