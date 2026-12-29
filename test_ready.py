import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("gradio")
SPACE = Path(__file__).parent / "space"
sys.path.insert(0, str(SPACE))


def test_the_page_opens_with_what_the_tool_says_today():
    """The stored example must not get old. If this fails, run python space/make_ready.py"""
    spec = importlib.util.spec_from_file_location("space_app", SPACE / "app.py")      # by path, because the main folder has an app.py too
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    answer = json.loads((app.READY / "answer.json").read_text(encoding="utf8"))
    _, text, (now, _), below, changed = app.run_example("alone", "en", None)
    assert text == app.words(answer, "en", True) and below == app.again(answer, "en")
    assert Path(changed["value"]).stat().st_size == (app.READY / "changed_design.stl").stat().st_size
