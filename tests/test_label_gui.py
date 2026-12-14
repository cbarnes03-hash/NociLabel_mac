"""Labelling page: driven offscreen with synthetic cases."""
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from tests.synthetic_label import make_label_case
from vitaldb_explorer import data_access as da
from vitaldb_explorer.gui import common
from vitaldb_explorer.gui.label_page import LabelPage
from vitaldb_explorer.labelling import sources as SRC
from vitaldb_explorer.labelling import store as ST

N_WIN = 6


def pump(cond=lambda: False, timeout=20.0):
    app = QApplication.instance()
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


@pytest.fixture()
def env(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    paths = {}
    for cid in (1, 2, 3):
        paths[cid] = make_label_case(tmp_path / f"c{cid}.vital", seed=cid, minutes=120)
    monkeypatch.setattr(da, "case_source", lambda cid: paths[int(cid)])
    da.clear_cache()
    rows = []
    for i in range(N_WIN):
        end = 3600.0 + 300 * (i // 3)
        rows.append({"window_id": f"{i % 3 + 1}_{int(end - 300)}", "case_id": i % 3 + 1, "split": "discovery",
                     "block_start_s": end - 300, "block_end_s": end,
                     "stratum": ["rule_positive", "quiet", "near_miss"][i % 3], "inclusion_prob": 0.5,
                     "N_stratum": 10, "rater2": i % 2 == 0})
    q = pd.DataFrame(rows).drop_duplicates("window_id")
    qpath = tmp_path / "queue.csv"
    q.to_csv(qpath, index=False)
    log = {"warn": [], "info": [], "confirm": True}
    monkeypatch.setattr(common, "warn", lambda p, t, m: log["warn"].append((t, m)))
    monkeypatch.setattr(common, "info", lambda p, t, m: log["info"].append((t, m)))
    monkeypatch.setattr(common, "confirm", lambda p, t, m, yes_text="Continue": log["confirm"])
    yield {"q": q, "qpath": qpath, "log": log, "tmp": tmp_path}
    from vitaldb_explorer.gui.workers import wait_all
    wait_all()                                                         # let prefetch threads finish before teardown


def make_page(env, rater="CB", role=1, autoplay=False):
    page = LabelPage()
    page.autoplay.setChecked(autoplay)
    page.load_queue(env["qpath"])
    page.rater_edit.setText(rater)
    page.role_box.setCurrentIndex(role - 1)
    page.show()
    return page


def start(page):
    page.start()
    assert pump(lambda: page._ready or page._finished), page.status.text()


def settle(page):
    assert pump(lambda: page._ready or page._finished), page.status.text()


def lab(page, key):
    """Label the whole window the quick way: one section covering the block (or none for cannot_tell), then save."""
    b0, b1 = page.block
    spans = [] if key == "cannot_tell" else [(b0, b1, key)]
    page.trend.set_spans(spans)
    page._spans_changed(page.trend.get_spans())
    page.save_window()


def pos(page):
    return page.counter.text()


def test_start_shows_monitor_with_three_default_lanes(env):
    page = make_page(env)
    assert not page.btn["nociceptive"].isEnabled()                     # nothing to label before a queue is started
    start(page)
    assert pos(page) == f"1 / {N_WIN}"
    assert all(b.isEnabled() for b in page.btn.values())
    assert page.selected() == ["ECG", "MAP", "CO2", "EEG"] and [ln.key for ln in page.canvas.lanes] == ["ECG", "MAP", "CO2", "EEG"]
    row = page.row()
    assert page.t_play == row["block_start_s"] and page.canvas.sweep_s == 30
    assert all(len(ln.t) > 0 for ln in page.canvas.lanes)


def side(page, key):
    return [t for t, *_ in next(ln for ln in page.canvas.lanes if ln.key == key).side]


def test_side_panels_sit_with_their_lane_and_follow_playhead_causally(env):
    page = make_page(env)
    start(page)
    row = page.row()
    assert side(page, "ECG")[0].startswith("HR") and side(page, "ECG")[1] != "--"
    assert side(page, "MAP")[1].count("/") == 1 and side(page, "MAP")[2].startswith("MAP ")
    assert side(page, "CO2")[0].startswith("EtCO") and side(page, "CO2")[1] != "--"
    eeg = side(page, "EEG")
    assert eeg[0] == "BIS" and eeg[2].startswith("SR") and eeg[3].startswith("SEF") and eeg[4].startswith("MF")
    abp = side(page, "MAP")
    assert abp[3].startswith("NIBP") and abp[3].count("/") == 1 and "--" not in abp[3]
    td = page.data["n.HR"]
    page.scrub(row["block_start_s"] + 100)
    i = np.searchsorted(td.t, page.t_play, side="right") - 1
    assert side(page, "ECG")[1] == f"{td.v[i]:.0f}"
    assert td.t[i] <= page.t_play                                      # never a later sample
    page.scrub(row["block_end_s"] + 500)                               # clamps to the window end
    assert page.t_play == row["block_end_s"]
    page.scrub(row["block_start_s"] - 500)
    assert page.t_play == row["block_start_s"]


def test_sef_panel_only_when_recorded(env):
    page = make_page(env)
    start(page)
    page.data.pop("n.SEF"); page.data.pop("n.MF")
    page.scrub(page.t_play + 5)
    assert len(side(page, "EEG")) == 3                                 # no SEF/MF lines when the tracks are absent
    assert "SEF" not in page.panels_shown() and "MF" not in page.panels_shown()


def test_nibp_line_only_when_recorded_and_held_causally(env):
    page = make_page(env)
    start(page)
    assert "NIBP" in page.panels_shown()
    td = page.data["n.NIBP_SBP"]
    page.scrub(page.t_play + 5)
    last = td.v[np.searchsorted(td.t, page.t_play, side="right") - 1]
    assert side(page, "MAP")[3].startswith(f"NIBP {last:.0f}/")        # latest cuff reading no newer than the playhead
    for k in ("n.NIBP_SBP", "n.NIBP_DBP", "n.NIBP_MAP"):
        page.data.pop(k)
    page.scrub(page.t_play + 5)
    assert len(side(page, "MAP")) == 3 and "NIBP" not in page.panels_shown()


def test_label_buttons_read_likely_and_unlikely(env):
    page = make_page(env)
    assert "Likely nociceptive" in page.btn["nociceptive"].text()
    assert "Unlikely" in page.btn["not_nociceptive"].text()


def test_playback_advances_pauses_at_end_and_tracks_viewed_fraction(env):
    page = make_page(env)
    start(page)
    b0, b1 = page.block
    page.advance(150)
    assert page.t_play == b0 + 150 and page.max_play == b0 + 150
    page.advance(-60)
    assert page.t_play == b0 + 90 and page.max_play == b0 + 150        # furthest point reached is remembered
    page.play()
    assert page.playing and page.timer.isActive()
    page.advance(1000)
    assert page.t_play == b1 and not page.playing and not page.timer.isActive()
    page.toggle_play()                                                 # at the end: replays from the start
    assert page.playing and page.t_play == b0
    page.toggle_play()
    assert not page.playing
    page.advance(150)
    lab(page, "nociceptive")
    assert page.store.revisions_frame().viewed_frac.iloc[0] == pytest.approx(1.0)


def test_autoplay_starts_each_window(env):
    page = make_page(env, autoplay=True)
    start(page)
    assert page.playing
    lab(page, "nociceptive"); settle(page)
    assert page.playing and page.t_play == page.block[0]


def test_sweep_and_speed_controls(env):
    page = make_page(env)
    start(page)
    page._step_sweep(1)
    assert page.sweep_s == 60 and page.canvas.sweep_s == 60
    page._step_sweep(-1); page._step_sweep(-1)
    assert page.sweep_s == 15
    page._step_speed(1)
    assert page.speed == 30
    page._step_speed(-1); page._step_speed(-1)
    assert page.speed == 5
    lab(page, "nociceptive")
    assert page.store.revisions_frame().sweep_s.iloc[0] == 15


def test_blinded_display_and_no_drug_data(env):
    page = make_page(env)
    start(page)
    assert set(page.track_boxes) == {"EEG", "ECG", "MAP", "Pleth", "CO2"}
    text = page.counter.text() + page.status.text() + page.cur_lbl.text() + page.clock.text()
    for secret in ("rule_positive", "quiet", "near_miss", "stratum"):
        assert secret not in text
    loaded = page.source._store(int(page.row()["case_id"])).loaded_names()
    assert loaded and not any(n.startswith("Orchestra/") or n == "EVENT" for n in loaded)


def test_label_undo_relabel_flow_keeps_history(env):
    page = make_page(env)
    start(page)
    assert page.next_btn.isEnabled() and not page.undo_btn.isEnabled()      # save&next is always available; undo not on the first window
    first = page.order[0]
    lab(page, "nociceptive"); settle(page)
    assert pos(page) == f"2 / {N_WIN}"
    lab(page, "cannot_tell"); settle(page)
    assert pos(page) == f"3 / {N_WIN}" and page.undo_btn.isEnabled()
    page.undo(); settle(page)                                          # back to window 2
    assert pos(page) == f"2 / {N_WIN}" and "not sure" in page.cur_lbl.text()
    assert page.next_btn.isEnabled()                                   # already labelled -> can move on
    lab(page, "not_nociceptive"); settle(page)                        # re-score -> jumps to first unlabelled
    assert pos(page) == f"3 / {N_WIN}"
    second = page.order[1]
    assert page.store.final_labels() == {first: "nociceptive", second: "not_nociceptive"}
    rev = page.store.revisions_frame()
    assert list(rev[rev.window_id == second].label) == ["cannot_tell", "not_nociceptive"]
    assert (rev.tracks_shown == "ECG,MAP,CO2,EEG").all() and rev.time_spent_s.notna().all()
    assert (rev.panels_shown == "HR,ABP,MAP,NIBP,EtCO2,BIS,SR,SEF,MF").all() and (rev.trend_span_s == 300).all()
    page.next(); settle(page)                                          # unmarked window: Save&next records 'not sure'
    assert pos(page) == f"4 / {N_WIN}" and page.store.current(page.order[2]) == "cannot_tell"


def test_next_button_walks_forward_after_undo(env):
    page = make_page(env)
    start(page)
    lab(page, "nociceptive"); settle(page)
    lab(page, "nociceptive"); settle(page)
    page.undo(); settle(page)
    page.undo(); settle(page)
    assert pos(page) == f"1 / {N_WIN}"
    page.next(); settle(page)
    assert pos(page) == f"2 / {N_WIN}"


def test_track_selection_limits_2_to_5(env):
    page = make_page(env)
    start(page)
    page.track_boxes["MAP"].setChecked(False)                          # 3 left
    assert pump(lambda: page._ready) and len(page.canvas.lanes) == 3
    page.track_boxes["CO2"].setChecked(False)                          # 2 left: allowed
    assert pump(lambda: page._ready) and len(page.canvas.lanes) == 2
    page.track_boxes["ECG"].setChecked(False)                          # would leave 1: refused
    assert page.track_boxes["ECG"].isChecked() and "At least 2" in page.status.text()
    page.track_boxes["Pleth"].setChecked(True)
    assert pump(lambda: page._ready) and len(page.canvas.lanes) == 3
    page.track_boxes["MAP"].setChecked(True); settle(page)
    page.track_boxes["CO2"].setChecked(True); settle(page)
    assert len(page.canvas.lanes) == 5                                 # all five at once
    assert "SNUADC/PLETH" in {td.name for td in page.data.values()}
    assert side(page, "Pleth")[0].startswith("SpO")
    lab(page, "nociceptive")
    assert page.store.revisions_frame().tracks_shown.iloc[0] == "ECG,MAP,Pleth,CO2,EEG"


def test_finish_export_and_resume(env):
    page = make_page(env)
    start(page)
    for k in range(N_WIN):
        lab(page, ("nociceptive", "not_nociceptive", "cannot_tell")[k % 3]); settle(page)
    assert page._finished and pos(page) == f"{N_WIN} / {N_WIN}"
    res = page.export_to(env["tmp"] / "export")
    df = pd.read_csv(res["labels"])
    assert len(df) == N_WIN and df.label_binary.notna().sum() == N_WIN - N_WIN // 3
    assert {"stratum", "inclusion_prob", "label", "label_binary", "case_id", "block_end_s"} <= set(df.columns)
    page.undo(); settle(page)                                          # review last window after finishing
    assert pos(page) == f"{N_WIN} / {N_WIN}"
    # resume: a new session for the same rater starts after the labelled windows (here: all done)
    again = make_page(env)
    again.start()
    assert pump(lambda: again._finished)


def test_resume_partway(env):
    page = make_page(env)
    start(page)
    lab(page, "nociceptive"); settle(page)
    lab(page, "nociceptive"); settle(page)
    again = make_page(env)
    start(again)
    assert pos(again) == f"3 / {N_WIN}" and again.store.current(again.order[0]) == "nociceptive"


def test_second_rater_sees_only_assigned_windows_in_own_order(env):
    p1 = make_page(env, "A", 1)
    p2 = make_page(env, "B", 2)
    start(p2)
    assert set(p2.order) == set(env["q"][env["q"].rater2].window_id)
    assert p2.order != [w for w in p1.order if w in p2.order] or len(p2.order) < 3
    assert p2.store.path.name == "labels_B.sqlite" and p2.store.path != ST.LabelStore(env["tmp"] / "labels_A.sqlite", "A").path


def test_research_mode_is_flagged_and_shows_drug(env):
    page = make_page(env)
    page.research_chk.setChecked(True)
    start(page)
    assert {"Propofol Ce", "Remifentanil Ce"} <= set(page.track_boxes)
    page.track_boxes["Propofol Ce"].setChecked(True)
    assert pump(lambda: page._ready)
    assert "Orchestra/PPF20_CE" in {td.name for td in page.data.values()}
    lab(page, "nociceptive")
    assert page.store.revisions_frame().research_mode.iloc[0] == 1


def test_research_mode_can_be_declined(env):
    env["log"]["confirm"] = False
    page = make_page(env)
    page.research_chk.setChecked(True)
    page.start()
    assert page.store is None


def test_start_validations(env):
    page = LabelPage()
    page.start()
    assert env["log"]["warn"][-1][0] == "No queue"
    page.load_queue(env["qpath"])
    page.start()
    assert env["log"]["warn"][-1][0] == "Rater ID needed"
    bad = env["tmp"] / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(bad, index=False)
    LabelPage().load_queue(bad)
    assert env["log"]["warn"][-1][0] == "Queue not usable"


def test_offline_pack_source(env):
    src = SRC.LiveSource(open_case=lambda cid: da.CaseStore(da.fetch_case_header(cid)))
    root = SRC.build_pack(env["q"], env["tmp"] / "pack", src, lead_s=900)
    page = make_page(env)
    page.use_pack(root)
    assert not page.research_chk.isEnabled()
    start(page)
    assert isinstance(page.source, SRC.PackSource)
    assert page.selected() == ["ECG", "MAP", "CO2", "EEG"] and all(len(ln.t) for ln in page.canvas.lanes)
    assert side(page, "ECG")[1] != "--" and side(page, "CO2")[1] != "--"
    lab(page, "not_nociceptive")
    assert page.store.final_labels()


def test_trend_strip_scrub_moves_playhead_inside_block(env):
    page = make_page(env)
    start(page)
    b0, b1 = page.block
    page.trend.scrubbed.emit((b0 + b1) / 2)
    assert page.t_play == pytest.approx((b0 + b1) / 2)
    page.trend.scrubbed.emit(b0 - 400)                                 # strip also shows pre-block context
    assert page.t_play == b0


def test_paint_is_fast_and_renders(env, tmp_path):
    page = make_page(env)
    page.resize(1280, 820)
    start(page)
    page.setup_btn.setChecked(False)
    page.advance(120)
    t0 = time.perf_counter()
    for _ in range(10):
        page.canvas.grab()
    per = (time.perf_counter() - t0) / 10
    assert per < 0.25, per
    img = page.grab()
    assert img.width() > 800 and not img.isNull()


def test_loading_bar_follows_download_progress(env):
    page = make_page(env)
    start(page)
    page._begin_loading()
    assert page.canvas.load_frac == -1.0 and page._load_anim.isActive()
    page._load_progress("Downloading case 7: 30 / 60 MB", page._token)
    assert page.canvas.load_frac == pytest.approx(0.5) and "50%" in page.canvas.message
    page._load_progress("Downloading case 7: 31 MB", page._token)
    assert page.canvas.load_frac == -1.0                               # size unknown: indeterminate
    page._load_progress("Downloading case 7: 59 / 60 MB", page._token - 1)
    assert page.canvas.load_frac == -1.0                               # stale window's progress is ignored
    page._end_loading()
    assert page.canvas.load_frac is None and not page._load_anim.isActive()
    page.canvas.load_frac = -1.0
    page.canvas.set_lanes([])
    page.canvas.grab()                                                 # paints both bar variants without error
    page.canvas.load_frac = 0.4
    page.canvas.grab()


# ------------------------------------------------------------------ marked sections on the trend line
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402


def mouse(strip, kind, t, button=Qt.LeftButton, y=30):
    """Send a press/move/release at case-time t on the trend strip."""
    pt = QPointF(strip.x_of(t), y)
    typ = {"press": QMouseEvent.MouseButtonPress, "move": QMouseEvent.MouseMove,
           "release": QMouseEvent.MouseButtonRelease}[kind]
    ev = QMouseEvent(typ, pt, strip.mapToGlobal(pt), button, button if kind != "release" else Qt.NoButton, Qt.NoModifier)
    {"press": strip.mousePressEvent, "move": strip.mouseMoveEvent, "release": strip.mouseReleaseEvent}[kind](ev)


def drag(strip, t0, t1, button=Qt.LeftButton):
    mouse(strip, "press", t0, button); mouse(strip, "move", (t0 + t1) / 2); mouse(strip, "move", t1)
    mouse(strip, "release", t1, button)


def test_drag_on_trend_marks_sections_in_the_current_brush(env):
    page = make_page(env)
    start(page)
    b0, b1 = page.block
    assert page.trend.span == (b0, b1)                                 # trend line = the 5-minute window
    drag(page.trend, b0 + 30, b0 + 90)                                 # default brush: likely nociception
    page.set_brush("not_nociceptive")
    drag(page.trend, b0 + 150, b0 + 200)
    sp = page.spans
    assert [k for *_x, k in sp] == ["nociceptive", "not_nociceptive"]
    assert abs(sp[0][0] - (b0 + 30)) < 1 and abs(sp[0][1] - (b0 + 90)) < 1
    assert "likely 60 s" in page.marks_lbl.text() and "unlikely 50 s" in page.marks_lbl.text()
    assert "not sure 190 s" in page.marks_lbl.text()                   # the rest is not sure


def test_click_makes_a_short_section_and_edges_resize_body_moves_right_click_removes(env):
    page = make_page(env)
    start(page)
    s, b0 = page.trend, page.block[0]
    mouse(s, "press", b0 + 100); mouse(s, "release", b0 + 100)         # plain click
    a, b, _k = page.spans[0]
    assert abs((b - a) - s.DEFAULT_SPAN_S) < 1e-6
    drag(s, b, b + 30)                                                  # drag the right edge outwards
    assert abs(page.spans[0][1] - (b + 30)) < 1
    mid = 0.5 * (page.spans[0][0] + page.spans[0][1])
    w = page.spans[0][1] - page.spans[0][0]
    drag(s, mid, mid + 40)                                              # drag the body
    assert abs(page.spans[0][0] - (a + 40)) < 1 and abs((page.spans[0][1] - page.spans[0][0]) - w) < 1e-6
    mid = 0.5 * (page.spans[0][0] + page.spans[0][1])
    mouse(s, "press", mid, Qt.RightButton)
    assert page.spans == []


def test_sections_stay_inside_the_block_merge_and_cut_the_other_kind(env):
    page = make_page(env)
    start(page)
    s, (b0, b1) = page.trend, page.block
    drag(s, b0 + 250, b1 + 500)                                         # past the end: clamped
    assert page.spans[0][1] <= b1 + 1e-6
    drag(s, b0 + 200, b0 + 260)                                         # same kind, overlapping: merges
    assert len(page.spans) == 1 and abs(page.spans[0][0] - (b0 + 200)) < 1
    page.set_brush("not_nociceptive")
    drag(s, b0 + 150, b0 + 240)                                         # other kind, drawn in from outside: cuts into it
    kinds = sorted((round(a - b0), round(b - b0), k) for a, b, k in page.spans)
    assert kinds == [(150, 240, "not_nociceptive"), (240, 300, "nociceptive")]


def test_keys_retype_the_selected_section(env):
    page = make_page(env)
    start(page)
    b0 = page.block[0]
    drag(page.trend, b0 + 40, b0 + 80)
    page.set_brush("not_nociceptive")                                   # a freshly drawn section is NOT retyped
    assert page.spans[0][2] == "nociceptive"
    mouse(page.trend, "press", b0 + 60); mouse(page.trend, "release", b0 + 60)    # click it to select
    page.set_brush("nociceptive")
    page.set_brush("not_nociceptive")                                   # keys 1/2 now retype the selected section
    assert page.spans[0][2] == "not_nociceptive"
    page.trend.delete_selected()
    assert page.spans == []


def test_save_records_sections_derived_label_and_unmarked_is_not_sure(env):
    page = make_page(env)
    start(page)
    wid, (b0, b1) = page.order[page.pos], page.block
    drag(page.trend, b0 + 30, b0 + 90)
    page.set_brush("not_nociceptive")
    drag(page.trend, b0 + 150, b0 + 200)
    page.save_window(); settle(page)
    fin = page.store.final_frame().set_index("window_id").loc[wid]
    assert fin.label == "nociceptive"                                   # any likely section -> nociceptive window
    assert abs(fin.noci_s - 60) < 1 and abs(fin.not_s - 50) < 1 and abs(fin.unsure_s - 190) < 2
    page.save_window(); settle(page)                                    # next window: nothing marked -> not sure
    assert page.store.final_frame().set_index("window_id").label.iloc[-1] in ("cannot_tell", "nociceptive")
    nxt = page.order[1]
    assert page.store.current(nxt) == "cannot_tell" and page.store.current_spans(nxt) == []
    assert [k for *_x, k in page.store.current_spans(wid)] == ["nociceptive", "not_nociceptive"]


def test_undo_restores_marks_and_export_lists_sections_and_second_labels(env):
    page = make_page(env)
    start(page)
    wid, b0 = page.order[0], page.block[0]
    drag(page.trend, b0 + 30, b0 + 90)
    page.save_window(); settle(page)
    page.undo(); settle(page)
    assert len(page.spans) == 1 and page.spans[0][2] == "nociceptive"     # re-scoring starts from the earlier marks
    assert len(page.trend.get_spans()) == 1
    res = page.export_to(env["tmp"] / "exp")
    import pandas as pd
    ms = pd.read_csv(res["marked_sections"])
    assert list(ms.kind) == ["nociceptive"] and abs(ms.duration_s.iloc[0] - 60) < 1
    sl = pd.read_csv(res["second_labels"])
    w = sl[sl.window_id == wid]
    assert len(w) == 300 and w.target.sum() == w.target.count() and 55 <= w.target.count() <= 65   # 1 inside, empty elsewhere
