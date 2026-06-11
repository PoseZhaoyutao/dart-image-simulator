from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_workbench_renders_and_runs_small_scene():
    app = Path(__file__).parents[1] / "app.py"
    at = AppTest.from_file(str(app), default_timeout=20).run()
    assert not at.exception
    assert at.title[0].value == "DART/DRACO 图像仿真工作台"
    assert any(button.label == "运行仿真" for button in at.button)
    assert any(tab.label == "真实 RAW" for tab in at.tabs)
    assert any(button.label == "处理 RAW" for button in at.button)
