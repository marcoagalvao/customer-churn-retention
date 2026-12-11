from streamlit.testing.v1 import AppTest


def _run():
    at = AppTest.from_file("../app/streamlit_app.py", default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_renders_all_tabs_without_errors():
    at = _run()
    assert at.title[0].value == "Customer Retention Studio"
    assert [t.label for t in at.tabs] == [
        "Score a customer",
        "Batch scoring",
        "Retention economics",
        "Model card",
    ]


def test_presets_change_the_prediction():
    at = _run()
    at.button[0].click().run()  # "New fiber customer · e-check"
    assert not at.exception
    assert at.session_state["f_contract"] == "Month-to-month"
    assert at.session_state["f_tenure"] == 4
