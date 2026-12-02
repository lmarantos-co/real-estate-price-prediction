from src.analysis import load_data

def test_data_quality():
    df=load_data()
    assert len(df)==900 and df.property_id.is_unique
    assert df.price_eur.gt(0).all() and df.notna().all().all()
