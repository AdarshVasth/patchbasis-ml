from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_demo_scene_components_and_noise_controls():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and len(a.metric)==3
    before=a.metric[1].value
    a.selectbox[0].set_value(1007)
    a.selectbox[1].set_value(4)
    a.slider[0].set_value(.25).run()
    assert not a.exception and a.metric[1].value!=before
    assert a.dataframe[0].value.shape==(3,3)
