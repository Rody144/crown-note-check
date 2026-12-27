"""Work out the example the page opens with, so a visitor sees a result at once.

python space/make_ready.py      run it again after any change of the measuring code (test_ready.py checks this)
"""
import json
import shutil

import app

app.READY.mkdir(exist_ok=True)
picture, _, (answer, _), _, changed = app.run_example("alone", "en", None)
shutil.copy(picture, app.READY / "crown.glb")
shutil.copy(changed["value"], app.READY / "changed_design.stl")
(app.READY / "answer.json").write_text(json.dumps(answer, indent=1), encoding="utf8")
print(json.dumps(answer))
