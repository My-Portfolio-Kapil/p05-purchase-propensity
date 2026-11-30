from streamlit.testing.v1 import AppTest


def run():
    at = AppTest.from_file("../app/app.py", default_timeout=60)
    return at.run()


def test_app_scores_default_session():
    at = run()
    assert not at.exception
    assert at.metric[0].label == "Purchase probability"
    assert at.metric[0].value.endswith("%")
    reasons = [m.value for m in at.markdown if "the chance" in m.value]
    assert len(reasons) == 3


def test_presets_change_the_probability():
    at = run()
    values = {}
    for preset in ["Low intent", "Likely buyer"]:
        at.segmented_control[0].set_value(preset).run()
        assert not at.exception
        values[preset] = int(at.metric[0].value.rstrip("%"))
    assert values["Likely buyer"] > values["Low intent"]
