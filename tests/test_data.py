import hashlib

import pandas as pd

from perishable.data import DATA_PATH, DATA_SHA256, hospital_rates, load_aachen, year_frame


def test_shape_and_dates():
    df = load_aachen()
    assert len(df) == 4018
    assert df.date.iloc[0] == pd.Timestamp("2008-01-01")
    assert df.date.iloc[-1] == pd.Timestamp("2018-12-31")
    assert (df.weekday == df.date.dt.weekday).all()


def test_checksum():
    assert hashlib.sha256(DATA_PATH.read_bytes()).hexdigest() == DATA_SHA256


def test_hospital_rates_match_the_record():
    df = load_aachen()
    r = hospital_rates(df, [2016, 2017, 2018])
    assert round(r["waste_rate"], 4) == 0.1168
    assert round(r["shortage_rate"], 4) == 0.0727
    r0 = hospital_rates(df, range(2008, 2016))
    assert round(r0["waste_rate"], 4) == 0.0924
    assert round(r0["shortage_rate"], 4) == 0.0605


def test_year_frame_2016_has_366_days():
    assert len(year_frame(load_aachen(), 2016)) == 366


def test_load_refuses_a_changed_file(tmp_path):
    import pytest
    changed = tmp_path / "changed.csv"
    changed.write_bytes(DATA_PATH.read_bytes() + b"\n")      # parses the same, but is not the published file
    with pytest.raises(ValueError, match="SHA-256"):
        load_aachen(changed)
