from streamlit.testing.v1 import AppTest


def test_navigation():
    app = AppTest.from_file("dashboard/app.py", default_timeout=90).run()
    assert not app.exception
    for page in app.sidebar.radio[0].options[1:]:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception, page
        if page == "Local Explainability":
            app.slider[0].set_value(0.55)
            app.number_input[0].set_value(0.4).run()
            assert not app.exception
            app.button[0].click().run()
            assert app.slider[0].value == 0.95
        if page == "Explanation Stability":
            for radio in app.main.radio:
                radio.set_value(radio.options[1])
            app.run()
            assert not app.exception
