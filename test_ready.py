import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("gradio")
sys.path.insert(0, str(Path(__file__).parent / "space"))


def test_the_page_opens_with_what_the_tool_says_today():
    """The stored example must not get old. If this fails, run python space/make_ready.py"""
    import app
    answer = json.loads((app.READY / "answer.json").read_text(encoding="utf8"))
    _, text, (now, _), below, changed = app.run_example("alone", "en", None)
    assert text == app.words(answer, "en", True) and below == app.again(answer, "en")
    assert Path(changed["value"]).stat().st_size == (app.READY / "changed_design.stl").stat().st_size
