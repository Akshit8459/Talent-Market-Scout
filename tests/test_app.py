from streamlit.testing.v1 import AppTest


def test_streamlit_resume(tmp_path, monkeypatch):
    from scout import preferences
    monkeypatch.setattr(preferences, "DB", tmp_path / "settings.db")
    monkeypatch.chdir(tmp_path)
    from scout.config import PROJECT_ROOT
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    app.text_input[0].set_value("Engineer, Texas")
    app.button[0].click().run()
    assert not app.exception and len(app.text_input) == 3
    app.text_input[1].set_value("Backend Engineer")
    app.text_input[2].set_value("Austin")
    app.button[1].click().run()
    assert not app.exception and not app.error
    assert app.session_state["graph_result"]["market_brief"].role == "Backend Engineer"


def test_save_and_clear_desktop_preferences(tmp_path, monkeypatch):
    from scout import preferences
    from scout.config import PROJECT_ROOT
    monkeypatch.setattr(preferences, "DB", tmp_path / "settings.db")
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    app.sidebar.text_area[0].set_value("Austin")
    app.sidebar.selectbox[-1].select("local")
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert preferences.stored_preferences().location == "Austin"
    assert preferences.stored_preferences().scope == "local"
    app.sidebar.button[1].click().run()
    assert not app.exception and preferences.stored_preferences() == preferences.Preferences()
    assert app.sidebar.text_area[0].value == ""


def test_ignore_saved_filters_for_one_search(tmp_path, monkeypatch):
    from scout import preferences
    from scout.config import PROJECT_ROOT
    monkeypatch.setattr(preferences, "DB", tmp_path / "settings.db")
    preferences.stored_preferences("save", {"work_mode": "remote"})
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    app.text_input[0].set_value("Data Analyst, Bangalore")
    app.button[0].click().run()
    assert app.session_state.graph_result["market_brief"].total_postings == 0
    app.checkbox[0].uncheck()
    app.button[0].click().run()
    assert app.session_state.graph_result["market_brief"].total_postings > 0
    assert preferences.stored_preferences().work_mode == "remote"
