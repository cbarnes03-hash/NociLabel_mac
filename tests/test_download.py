"""Case download: streamed with progress, times out instead of hanging, temp file removed afterwards."""
import http.server
import threading
from functools import partial

import pytest

from tests.synthetic_label import make_label_case
from vitaldb_explorer import data_access as da


@pytest.fixture()
def server(tmp_path, monkeypatch):
    make_label_case(tmp_path / "7.vital", seed=7, minutes=30)
    handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(tmp_path))
    handler.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(da.config, "cache_dir", lambda: tmp_path)
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_streamed_download_reports_progress_and_cleans_up(server, tmp_path, monkeypatch):
    url = f"{server}/7.vital"
    msgs = []
    p = da._download_vital(url, 7, progress=msgs.append, chunk=4096)
    assert p.exists() and p.stat().st_size > 0 and any("MB" in m for m in msgs)
    p.unlink()
    monkeypatch.setattr(da, "case_source", lambda cid: url)
    hdr = da.fetch_case_header(7, use_cache=False)
    st = da.CaseStore(hdr)
    st.ensure_tracks(["Solar8000/HR"], progress=msgs.append)
    assert st.get("Solar8000/HR") is not None
    assert not list(tmp_path.glob("tmp_case_*"))                         # temp file deleted


def test_missing_case_gives_friendly_error(server):
    with pytest.raises(da.DataAccessError, match="not available"):
        da._download_vital(f"{server}/999.vital", 999)


def test_cancel_stops_download(server, tmp_path):
    tok = da.CancelToken()
    tok.cancel()
    with pytest.raises(Exception):
        da._download_vital(f"{server}/7.vital", 7, cancel=tok)
    assert not list(tmp_path.glob("tmp_case_*"))
