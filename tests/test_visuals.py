"""Visuals: <<scene>> cues, portrait, folder provider, procedural fallback, per-scene zoom, mvp visuals (offline)."""
import json

import pytest
import yaml
from PIL import Image

from synth import make_speech
from monovid_plus import imageladder as L
from monovid_plus.align import align_script
from monovid_plus.cli import main
from monovid_plus.layers.background import BackgroundLayer
from monovid_plus.parser2 import parse_script
from monovid_plus.planner import make_plan
from monovid_plus.procedural import KINDS, procedural
from monovid_plus.style import load_style

SCRIPT = ("<<scene gas station at night>>\nNobody knew why the lights went out. He walked inside and the door shut. "
          "<<sfx door_creak>>\n\nThe clerk never looked up from the counter. What was that sound? Run.")


def test_cues_are_stripped_from_speech_and_land_on_the_next_word():
    p = parse_script(SCRIPT)
    assert "<<" not in " ".join(p.words) and p.words[0] == "Nobody"
    assert p.cues[0] == {"index": 0, "kind": "scene", "args": "gas station at night"}
    assert p.cues[1]["kind"] == "sfx" and p.cues[1]["args"] == "door_creak" and p.words[p.cues[1]["index"]] == "The"
    assert p.meta()["cues"] == p.cues


@pytest.fixture(scope="module")
def planfile(tmp_path_factory):
    d = tmp_path_factory.mktemp("vis")
    p = parse_script(SCRIPT)
    make_speech(p.words, d / "v.wav")
    wf = align_script(p, d / "v.wav", aligner="vad", cache_dir=d, log=lambda *a: None)
    plan = make_plan(wf, "story", size="1080x1920", fps=30, audio=str(d / "v.wav"))
    plan.save(d / "plan.json")
    (d / "script.txt").write_text(SCRIPT, encoding="utf-8")
    return d, plan


def test_scene_cue_becomes_a_scene_query_and_survives_in_plan_meta(planfile):
    d, plan = planfile
    assert plan.scenes[0]["queries"] == ["gas station at night"]
    assert plan.meta["cues"][1]["kind"] == "sfx"


def test_procedural_kinds_are_deterministic_dark_and_sized():
    for k in KINDS:
        a, b = procedural(k, (270, 480), 2), procedural(k, (270, 480), 2)
        assert a.size == (270, 480) and a.tobytes() == b.tobytes()
        assert __import__("numpy").asarray(a.convert("L")).mean() < 90                 # dark enough for white captions
    assert procedural("fog", (64, 64), 1).tobytes() != procedural("fog", (64, 64), 2).tobytes()
    with pytest.raises(ValueError):
        procedural("lava", (8, 8))


def make_batch(folder):
    folder.mkdir()
    for name, size in [("gas_station_night.png", (1500, 900)), ("rain_window.png", (1500, 900)), ("alley_fog_portrait.png", (900, 1500))]:
        Image.new("RGB", size, (30, 40, 50)).save(folder / name)
    (folder / "tags.json").write_text(json.dumps({"rain_window.png": ["wet", "glass"]}), encoding="utf-8")


def test_folder_provider_matches_names_and_tags(tmp_path):
    make_batch(tmp_path / "kg")
    fp = L.FolderProvider(tmp_path / "kg")
    assert fp.name == "folder:kg"
    assert fp.search("gas station at night")[0][0].endswith("gas_station_night.png")
    assert fp.search("wet glass")[0][0].endswith("rain_window.png")
    assert fp.search("volcano") == []
    with pytest.raises(RuntimeError):
        L.FolderProvider(tmp_path / "missing")


def test_orientation_decides_what_is_acceptable(tmp_path):
    make_batch(tmp_path / "kg")
    land = L.Ladder(tmp_path / "c1", [L.FolderProvider(tmp_path / "kg")], None, log=lambda *_: None)
    port = L.Ladder(tmp_path / "c2", [L.FolderProvider(tmp_path / "kg")], None, orientation="portrait", min_width=1200,
                    log=lambda *_: None)
    assert L.orientation_for("1080x1920") == "portrait" and L.orientation_for("1920x1080") == "landscape"
    assert land.resolve(["alley fog"], ["x"]).level >= 3                       # portrait picture rejected for a landscape video
    assert port.resolve(["alley fog"], ["x"]).level == 0                       # ... and accepted for a vertical one


def test_procedural_fallback_replaces_library_and_card_and_rotates_kinds(tmp_path):
    lad = L.Ladder(tmp_path / "c", [], None, fallback="procedural", size=(270, 480), log=lambda *_: None)
    rs = [lad.resolve([f"topic{i}"], ["x"]) for i in range(3)]
    assert [r.level for r in rs] == [5, 5, 5] and [r.source for r in rs] == ["procedural:fog", "procedural:dust", "procedural:vhs"]
    assert all(Image.open(r.path).size == (270, 480) for r in rs)
    with pytest.raises(ValueError):
        L.Ladder(tmp_path / "c", [], None, fallback="mystery")


def test_mvp_visuals_end_to_end_offline(planfile, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)                      # the generated style path is relative to the plan folder / cwd
    d, plan = planfile
    make_batch(tmp_path / "kg")
    out = tmp_path / "plan_v.json"
    assert main(["visuals", str(d / "plan.json"), "--script", str(d / "script.txt"), "--out", str(tmp_path / "b"), "-o", str(out),
                 "--providers", f"folder:{tmp_path / 'kg'}", "--fallback", "procedural", "--orientation", "any", "--visual-cache", str(tmp_path / "cache")]) == 0
    pl = json.loads(out.read_text(encoding="utf-8"))
    first = pl["scenes"][0]["image"]
    assert first["query"] == "gas station at night" and first["level"] == 0           # the <<scene>> cue led the search
    assert (tmp_path / "b" / "attribution.txt").read_text(encoding="utf-8").startswith("Images:")
    assert json.loads((d / "plan.json").read_text(encoding="utf-8"))["scenes"][0].get("image") is None   # -o left the source plan alone
    assert "no matching asset" in capsys.readouterr().out or all(s["image"]["level"] < 3 for s in pl["scenes"])
    from monovid_plus.data import Plan
    from monovid_plus.render import Compositor
    comp = Compositor(Plan.load(out))
    assert comp.frame(0.5).size == (1080, 1920)


def test_scene_zoom_moves_then_holds_and_alternates_direction(tmp_path):
    Image.new("RGB", (800, 1400), (10, 10, 10)).save(tmp_path / "a.png")
    im = Image.new("RGB", (800, 1400), (0, 0, 0))
    for x in range(0, 800, 50):                                                          # a grid so zoom is visible
        for y in range(0, 1400, 50):
            if (x + y) // 50 % 2:
                im.paste((255, 255, 255), (x, y, x + 50, y + 50))
    im.save(tmp_path / "a.png")
    def layer(**kw):
        y = tmp_path / "s.yaml"
        y.write_text(yaml.safe_dump({"extends": "story", "name": "t", "background": {"type": "image", "files": [str(tmp_path / "a.png")], **kw}}))
        return BackgroundLayer(load_style(str(y)), 270, 480)
    bg = layer(ken_burns=0.3, kb_mode="scene", kb_period=4)
    f = lambda t, sid: bg.at(0, t, None, t, sid).convert("L").tobytes()
    assert f(0, 0) != f(2, 0) != f(4, 0) and f(4, 0) == f(6, 0)                          # moves for kb_period, then holds
    assert f(0, 1) == f(4, 0) and f(4, 1) == f(0, 0)                                     # odd scene zooms out
    assert bg.key(0, 6.0, None, 6.0, 0) == bg.key(0, 9.0, None, 9.0, 0)                  # held frames can be reused
    with pytest.raises(ValueError):
        layer(ken_burns=0.3, kb_mode="spin")
