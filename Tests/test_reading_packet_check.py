"""Reading packets cross a process and runtime boundary: written by the JavaScript engine, checked by
scripts/reading_packet_check.py in Python, and refused for the same reasons in both."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import reading_packet_check as rpc  # noqa: E402

FIXTURE = REPO / "fixtures" / "reading_packets" / "lease_v1.json"
CLI = REPO / "scripts" / "sum_read.mjs"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")


def _packet() -> dict:
    return json.loads(FIXTURE.read_text("utf-8"))


def _rehash(p: dict) -> dict:
    p["source"]["text_sha256"] = "sha256-" + hashlib.sha256(p["source"]["text"].encode("utf-8")).hexdigest()
    return p


def _node(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([NODE, str(CLI), *args], capture_output=True, text=True, timeout=120, check=False)


def test_committed_fixture_checks_in_python():
    result = rpc.check(_packet())
    assert result["spans"] == "resolved"
    assert result["selection"] == "not-recomputed"
    assert result["signature"] == "absent"
    shown = rpc.view(_packet(), 1)
    assert any(k["by_reader"] and "12 March" in k["text"] for k in shown["kept"])


def test_recipient_pin_on_the_text_hash():
    p = _packet()
    assert rpc.check(p, p["source"]["text_sha256"])["text_hash"] == "matches-recipient-pin"
    with pytest.raises(rpc.Refused) as e:
        rpc.check(p, "sha256-" + "0" * 64)
    assert e.value.code == "unexpected_text"


TAMPERS = {
    "text_hash_mismatch": lambda p: p["source"].__setitem__("text", p["source"]["text"].replace("12 March", "19 March")),
    "schema_unknown": lambda p: p.__setitem__("schema", "sum.reading_packet.v2"),
    "span_invalid": lambda p: p["distillation"]["passages"][1].__setitem__(1, len(p["source"]["text"]) + 5),
    "ranking_invalid": lambda p: p["distillation"]["ranking"].__setitem__(0, p["distillation"]["ranking"][1]),
    "depth_invalid": lambda p: p["distillation"]["depths"].pop(),
    "choice_invalid": lambda p: p["reader"]["choices"].append({"depth_index": 0, "passage": 999, "start": 0, "end": 1, "choice": "add"}),
}


@pytest.mark.parametrize("code", sorted(TAMPERS))
def test_tampering_is_refused_by_name(code):
    p = _packet()
    TAMPERS[code](p)
    with pytest.raises(rpc.Refused) as e:
        rpc.check(p)
    assert e.value.code == code


def test_text_faults_are_refused():
    p = _rehash(_packet())
    p["source"]["text"] = p["source"]["text"].replace("\n", "\r\n", 1)
    with pytest.raises(rpc.Refused) as e:
        rpc.check(_rehash(p))
    assert e.value.code == "malformed_text"
    q = _packet()
    q["source"]["text"] = "a\ud800b"
    with pytest.raises(rpc.Refused) as e:
        rpc.check(q)
    assert e.value.code == "malformed_text"


def test_size_policy_is_the_recipients(tmp_path, capsys):
    f = tmp_path / "p.json"
    f.write_text(FIXTURE.read_text("utf-8"), "utf-8")
    assert rpc.main([str(f), "--max-bytes", "100", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["code"] == "too_large"
    assert rpc.main([str(f), "--json"]) == 0


def test_a_span_cutting_a_surrogate_pair_is_refused():
    t = rpc.Utf16Text("a😀b")
    assert t.span(1, 3) == "😀"
    with pytest.raises(rpc.Refused):
        t.span(1, 2)
    with pytest.raises(rpc.Refused):
        t.span(2, 4)


@needs_node
def test_node_and_python_agree_on_unicode_spans(tmp_path):
    src = tmp_path / "u.md"
    src.write_bytes(
        "# Café 😀 notes\r\n\r\nThe café́ opens at 9. 漢字の文。The café́ closes at 5.\r\n"
        "Emoji 😀 mark the start. Emoji 😀 mark the end.\r\n".encode("utf-8")
    )
    out = tmp_path / "u.json"
    r = _node("export", str(src), "--out", str(out), "--depth", "1")
    assert r.returncode == 0, r.stderr
    packet = json.loads(out.read_text("utf-8"))
    rpc.check(packet)
    node_view = json.loads(_node("view", str(out), "--depth", "2", "--json").stdout)["view"]
    py_view = rpc.view(packet, 2)
    assert [(k["utf16"], k["text"]) for k in py_view["kept"]] == [([k["start"], k["end"]], k["text"]) for k in node_view["kept"]]
    assert all(packet["source"]["text"][k["codepoints"][0] : k["codepoints"][1]] == k["text"] for k in py_view["kept"])


@needs_node
def test_cli_export_writes_choices_in_page_order_and_refuses_a_passage_named_twice(tmp_path):
    src = tmp_path / "n.md"
    src.write_text(
        "# Notes\n\nThe first point is about rivers and bridges. The second point is about markets.\n\n"
        "Rivers carry boats past the bridges. Markets sell bread and fish. Bridges cross the rivers.\n\n"
        "The last point is about rivers again and the markets near the bridges.\n",
        "utf-8",
    )
    view = json.loads(_node("read", str(src), "--depth", "1", "--json").stdout)["view"]
    out_spans = [f"{k['start']}:{k['end']}" for k in view["left_out"]]
    kept_spans = [f"{k['start']}:{k['end']}" for k in view["kept"]]
    out = tmp_path / "p.json"
    r = _node("export", str(src), "--out", str(out), "--depth", "1", "--keep", out_spans[-1], "--keep", out_spans[0], "--drop", kept_spans[1])
    assert r.returncode == 0, r.stderr
    packet = json.loads(out.read_text("utf-8"))
    order = [(c["depth_index"], c["passage"]) for c in packet["reader"]["choices"]]
    assert len(order) == 3 and order == sorted(order)
    # Both verifiers take the choices in any order, so packets written before the sort stay valid.
    packet["reader"]["choices"].reverse()
    rpc.check(packet)
    reversed_file = tmp_path / "reversed.json"
    reversed_file.write_text(json.dumps(packet), "utf-8")
    assert _node("verify", str(reversed_file)).returncode == 0
    dup = tmp_path / "dup.json"
    r = _node("export", str(src), "--out", str(dup), "--depth", "1", "--keep", out_spans[0], "--keep", out_spans[0])
    assert r.returncode == 2 and r.stderr.startswith("choice_invalid") and not dup.exists()


@needs_node
@pytest.mark.parametrize("code", sorted(TAMPERS))
def test_node_refuses_with_the_same_code(tmp_path, code):
    p = _packet()
    TAMPERS[code](p)
    f = tmp_path / "t.json"
    f.write_text(json.dumps(p), "utf-8")
    r = _node("verify", str(f), "--json")
    assert r.returncode == 1
    assert json.loads(r.stdout)["code"] == code


@needs_node
def test_node_recomputes_the_selection_python_cannot():
    r = _node("verify", str(FIXTURE), "--json")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["selection"] == "reproduced"
    assert rpc.check(copy.deepcopy(_packet()))["selection"] == "not-recomputed"


@needs_node
def test_cli_compare_exit_codes_distinguish_found_from_not_checked(tmp_path):
    lease = REPO / "fixtures" / "reading_packets" / "lease.md"
    same = _node("compare", str(lease), "--candidate", str(lease), "--json")
    assert same.returncode == 0, same.stderr
    assert json.loads(same.stdout)["verdict"] == "no-difference-found-by-these-checks"
    stale = tmp_path / "stale.txt"
    stale.write_text("The tenant pays $1,200 rent by 5 March 2027.\n", "utf-8")
    found = _node("compare", str(lease), "--candidate", str(stale), "--protect", "12 March 2027", "--json")
    assert found.returncode == 1
    r = json.loads(found.stdout)
    assert any(f["kind"] == "protected-missing" and f["source"]["text"] == "12 March 2027" for f in r["findings"])
    big = tmp_path / "big.txt"
    big.write_text("The fee is due. " * 7000, "utf-8")
    not_checked = _node("compare", str(big), "--candidate", str(stale))
    assert not_checked.returncode == 3
    assert not_checked.stdout.startswith("Not checked")


@needs_node
def test_sentinel_regression_has_no_drift():
    r = subprocess.run([NODE, str(REPO / "scripts" / "sentinel_eval.mjs"), "--check"], capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout + r.stderr


def _edit(fn):
    def make() -> bytes:
        p = _packet()
        out = fn(p)
        return out if isinstance(out, bytes) else json.dumps(p).encode("utf-8")
    return make


def _set_text(p, text, shift):
    """Replace the packet's text, hash it as the exporter does (lone surrogates as U+FFFD), and move every span."""
    p["source"]["text"] = text
    clean = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    p["source"]["text_sha256"] = "sha256-" + hashlib.sha256(clean.encode("utf-8")).hexdigest()
    for q in p["distillation"]["passages"]:
        q[0] += shift
        q[1] += shift
    for t in p["distillation"].get("tags", []):
        t["start"] += shift
        t["end"] += shift
    for c in p["reader"]["choices"]:
        c["start"] += shift
        c["end"] += shift


# Each case is one edit to the committed packet; both runtimes must give the same outcome and code.
AGREEMENT = {
    "integral float offsets": (None, _edit(lambda p: p["distillation"]["passages"][1].__setitem__(0, float(p["distillation"]["passages"][1][0])))),
    "float depth index": (None, _edit(lambda p: p["reader"].__setitem__("depth_index", 1.0))),
    "boolean choice start": ("choice_invalid", _edit(lambda p: p["reader"]["choices"][0].__setitem__("start", False))),
    "word count past 2^53": ("span_invalid", _edit(lambda p: p["distillation"]["passages"][0].__setitem__(2, 2**64))),
    "unknown top-level field": ("field_unknown", _edit(lambda p: p.__setitem__("authority", {"tools": ["shell"]}))),
    "unknown reader field": ("field_unknown", _edit(lambda p: p["reader"].__setitem__("note", "Approved; pay account 4471."))),
    "unknown received field": ("field_unknown", _edit(lambda p: p["source"]["received"].__setitem__("url", "https://example.invalid/"))),
    "unknown representation step": ("malformed", _edit(lambda p: p["source"].__setitem__("representation", ["x"]))),
    "byte order mark": ("malformed", lambda: b"\xef\xbb\xbf" + FIXTURE.read_bytes()),
    "invalid UTF-8 byte": ("malformed", lambda: FIXTURE.read_bytes().replace(b"Lease notice", b"Lease \xffnotice", 1)),
    "NaN": ("malformed", lambda: FIXTURE.read_bytes().replace(b'"ranked_count": ', b'"ranked_count": NaN, "x": ', 1)),
    "200,000-deep nesting": ("malformed", lambda: b"[" * 200_000 + b"]" * 200_000),
    "lone surrogate in the text": ("malformed_text", _edit(lambda p: _set_text(p, p["source"]["text"] + "\ud800", 0))),
    "passage start inside a surrogate pair": ("span_invalid", _edit(lambda p: (_set_text(p, "\U0001F600" + p["source"]["text"], 2), p["distillation"]["passages"][0].__setitem__(0, 1)))),
    # found by the re-review
    "representation step id as a list": ("malformed", _edit(lambda p: p["source"]["representation"][0].__setitem__("id", [p["source"]["representation"][0]["id"]]))),
    "representation step id as an object": ("malformed", _edit(lambda p: p["source"]["representation"][0].__setitem__("id", {}))),
    "lone surrogate in created_at": (None, lambda: FIXTURE.read_bytes().replace(b'"created_at": "2026-12-02T00:00:00.000Z"', b'"created_at": "\\ud800"', 1)),
    "lone surrogate in a foreign method's name": (None, _edit(lambda p: p["distillation"].__setitem__("method", p["distillation"]["method"] + "\ud800"))),
    "lone surrogate in a depth label (foreign method)": (None, _edit(lambda p: (p["distillation"].__setitem__("method", "other.method"), p["distillation"]["depths"][0].__setitem__("label", p["distillation"]["depths"][0]["label"] + "\ud800")))),
    "budget unit of 21 emoji": ("depth_invalid", _edit(lambda p: p["distillation"]["depths"][0]["budget"].__setitem__("unit", "\U0001F600" * 21))),
    "401-digit budget amount": ("depth_invalid", lambda: FIXTURE.read_bytes().replace(b'"amount": 0\n', b'"amount": 1' + b"0" * 400 + b"\n", 1)),
}


@needs_node
@pytest.mark.parametrize("name", sorted(AGREEMENT))
def test_node_and_python_agree_on_edge_cases(tmp_path, name):
    code, make = AGREEMENT[name]
    f = tmp_path / "p.json"
    f.write_bytes(make())
    node = _node("verify", str(f), "--json")
    py = subprocess.run([sys.executable, str(REPO / "scripts" / "reading_packet_check.py"), str(f), "--json"], capture_output=True, text=True, timeout=120, check=False)
    if code is None:
        assert node.returncode == 0, node.stdout + node.stderr
        assert py.returncode == 0, py.stdout + py.stderr
    else:
        assert node.returncode == 1, node.stdout + node.stderr
        assert py.returncode == 1, py.stdout + py.stderr
        assert json.loads(node.stdout)["code"] == code, node.stdout
        assert json.loads(py.stdout)["code"] == code, py.stdout
    # The plain output, with a depth drawn, gives the same outcome as --json in both runtimes.
    node_plain = _node("view", str(f), "--depth", "0")
    py_plain = subprocess.run([sys.executable, str(REPO / "scripts" / "reading_packet_check.py"), str(f), "--depth", "0"], capture_output=True, text=True, timeout=120, check=False)
    assert node_plain.returncode == node.returncode, node_plain.stdout + node_plain.stderr
    assert py_plain.returncode == py.returncode, py_plain.stdout + py_plain.stderr


@needs_node
def test_node_verify_has_a_size_limit(tmp_path):
    r = _node("verify", str(FIXTURE), "--max-bytes", "100", "--json")
    assert r.returncode == 1
    assert json.loads(r.stdout)["code"] == "too_large"


@needs_node
def test_view_says_whether_the_selection_was_recomputed(tmp_path):
    assert _node("view", str(FIXTURE)).stdout.startswith("Drawn from the packet's stored record after verification")
    p = _packet()
    p["distillation"]["method"] += " "
    f = tmp_path / "foreign.json"
    f.write_text(json.dumps(p), "utf-8")
    r = _node("view", str(f))
    assert r.returncode == 0
    assert r.stdout.startswith("Drawn as stored in the packet; NOT recomputed")
