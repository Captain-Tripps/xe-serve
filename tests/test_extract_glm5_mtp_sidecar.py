#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""GPU-free, network-free tests for tools/extract_glm5_mtp_sidecar.py.

Synthetic safetensors shards are served by a local Range-capable http.server on 127.0.0.1 (the
tool is pointed at it through HF_ENDPOINT); every request is recorded so the tests can prove only
the header ranges and the selected tensors' bytes are ever transferred.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import struct
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import extract_glm5_mtp_sidecar as tool  # noqa: E402

REPO = "zai-org/GLM-5.3-Flash"
L = 45
P = f"model.language_model.layers.{L}."
ALT = f"model.layers.{L}."
DTYPE_SIZE = {"F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I16": 2, "U8": 1, "I8": 1}


# ------------------------------------------------------------------ synthetic checkpoint


def prod(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def tensor_bytes(name, dtype, shape):
    n = prod(shape) * DTYPE_SIZE[dtype]
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out += hashlib.sha256(f"{name}/{ctr}".encode()).digest()
        ctr += 1
    return bytes(out[:n])


def st_write(tensors):
    """tensors: ordered list of (name, dtype, shape[, raw]) -> (shard bytes, header dict)."""
    hdr, blobs, off = {"__metadata__": {"format": "pt"}}, [], 0
    for ent in tensors:
        name, dtype, shape = ent[:3]
        raw = ent[3] if len(ent) > 3 else tensor_bytes(name, dtype, shape)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    js = json.dumps(hdr, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 8)
    return struct.pack("<Q", len(js)) + js + b"".join(blobs), hdr


def st_read(blob):
    """Tiny pure-Python safetensors reader: returns {name: (dtype, shape, bytes)}, header_len."""
    n = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8:8 + n].decode())
    out = {}
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        a, b = ent["data_offsets"]
        out[name] = (ent["dtype"], ent["shape"], blob[8 + n + a:8 + n + b])
    return out, n, hdr


BIG = 100000  # unrelated tensors are large so any leak into the transfer is obvious

SHARD1 = [
    (f"model.language_model.layers.3.self_attn.q_proj.weight", "BF16", [BIG // 4, 2]),
    (P + "eh_proj.weight", "BF16", [4, 8]),
    (P + "enorm.weight", "BF16", [8]),
    (f"model.language_model.layers.3.mlp.gate.weight", "F32", [BIG // 8]),
    (ALT + "hnorm.weight", "BF16", [8]),
    (P + "mlp.experts.0.gate_proj.weight", "F8_E4M3", [64, 64]),
    (f"model.language_model.layers.4.input_layernorm.weight", "BF16", [BIG // 4]),
]
SHARD2 = [
    (f"model.language_model.layers.3.mlp.experts.0.up_proj.weight", "F8_E4M3", [BIG, 1]),
    (P + "mlp.experts.0.gate_proj.weight_scale_inv", "F32", [2, 2]),
    (P + "mlp.experts.0.down_proj.weight", "F8_E4M3", [32, 32]),
    (f"model.language_model.layers.5.mlp.gate.weight", "F32", [BIG // 8]),
    (ALT + "shared_head.norm.weight", "BF16", [8]),
    (P + "mlp.shared_experts.up_proj.weight", "I32", [3, 3]),
    ("model.embed_tokens.weight", "BF16", [BIG // 4]),
]
S1, S2 = "model-00001-of-00062.safetensors", "model-00002-of-00062.safetensors"


def selected(name):
    return name.startswith(P) or name.startswith(ALT)


def norm(name):
    return P + name[len(ALT):] if name.startswith(ALT) else name


def build_repo(shard1=SHARD1, shard2=SHARD2, config=None, weight_map_extra=None):
    files, wm = {}, {}
    for fname, ts in ((S1, shard1), (S2, shard2)):
        blob, _ = st_write(ts)
        files[fname] = blob
        for ent in ts:
            wm[ent[0]] = fname
    wm.update(weight_map_extra or {})
    files["model.safetensors.index.json"] = json.dumps(
        {"metadata": {"total_size": 1}, "weight_map": wm}).encode()
    files["config.json"] = json.dumps(
        config if config is not None else {"model_type": "glm5", "num_hidden_layers": L}
    ).encode()
    return files


def expected_outputs(shard1=SHARD1, shard2=SHARD2):
    exp = {}
    for ts in (shard1, shard2):
        for ent in ts:
            if selected(ent[0]):
                exp[norm(ent[0])] = (ent[1], ent[2],
                                     ent[3] if len(ent) > 3 else tensor_bytes(*ent[:3]))
    return exp


def abs_ranges(blob, keep):
    n = struct.unpack("<Q", blob[:8])[0]
    hdr = json.loads(blob[8:8 + n].decode())
    return [(8 + n + e["data_offsets"][0], 8 + n + e["data_offsets"][1])
            for k, e in hdr.items() if k != "__metadata__" and keep(k)]


# ------------------------------------------------------------------ local HTTP server


class Repo:
    def __init__(self, files):
        self.files = files
        self.log = []  # dicts: file, range, status, auth
        self.fail_after = None  # requests beyond this count answer 500
        self.mode = None  # None | "ignore_range" | "short" | "bad_cr"
        self.lock = threading.Lock()

    def is_data(self, fname, a):
        blob = self.files.get(fname, b"")
        if not fname.endswith(".safetensors"):
            return False
        return a >= 8 + struct.unpack("<Q", blob[:8])[0]


def make_handler(repo):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            m = re.fullmatch(r"/(.+?)/resolve/([^/]+)/(.+)", self.path)
            if not m or m.group(1) != REPO:
                self.send_error(404)
                return
            fname = m.group(3)
            rng = self.headers.get("Range")
            with repo.lock:
                count = len(repo.log) + 1
                ent = {"file": fname, "range": None, "status": None,
                       "auth": self.headers.get("Authorization")}
                repo.log.append(ent)
            if fname not in repo.files:
                ent["status"] = 404
                self.send_error(404)
                return
            if repo.fail_after is not None and count > repo.fail_after:
                ent["status"] = 500
                self.send_error(500)
                return
            blob = repo.files[fname]
            if rng is None:
                ent["status"] = 200
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            a, b = (int(x) for x in re.fullmatch(r"bytes=(\d+)-(\d+)", rng).groups())
            ent["range"] = (a, b + 1)
            data = repo.is_data(fname, a)
            if repo.mode == "ignore_range":
                ent["status"] = 200
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            body = blob[a:b + 1]
            ent["status"] = 206
            if repo.mode == "bad_cr" and data:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a + 1}-{b + 1}/{len(blob)}")
            else:
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if repo.mode == "short" and data:
                self.wfile.write(body[:len(body) // 2])
                self.wfile.flush()
                self.close_connection = True
                return
            self.wfile.write(body)

    return H


@contextlib.contextmanager
def serve(files):
    repo = Repo(files)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(repo))
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    th.start()
    repo.url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield repo
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(5)


def run_tool(argv, endpoint=None, token=""):
    out, err = io.StringIO(), io.StringIO()
    env = {"HF_ENDPOINT": endpoint or "http://127.0.0.1:1", "HF_TOKEN": token}
    with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), \
            contextlib.redirect_stderr(err):
        try:
            rc = tool.main(argv)
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


FAST = ["--retries", "1", "--backoff", "0"]


def data_reqs(repo, start=0):
    return [e for e in repo.log[start:] if e["range"] and repo.is_data(e["file"], e["range"][0])]


def check_output(out_dir, files):
    blob = Path(out_dir, "model.safetensors").read_bytes()
    got, n, hdr = st_read(blob)
    exp = expected_outputs()
    assert set(got) == set(exp), (sorted(got), sorted(exp))
    for name, (dtype, shape, raw) in exp.items():
        assert got[name] == (dtype, shape, raw), name
    assert all(k == "__metadata__" or k.startswith(P) for k in hdr)
    assert hdr["__metadata__"] == {"format": "pt"}
    # alignment / padding / layout
    assert n % 8 == 0 and (8 + n) % 8 == 0
    raw_hdr = blob[8:8 + n]
    assert raw_hdr.endswith(b"}") or raw_hdr.rstrip(b" ").endswith(b"}")
    assert raw_hdr[len(raw_hdr.rstrip(b" ")):] == b" " * (n - len(raw_hdr.rstrip(b" ")))
    off = 0
    names = [k for k in hdr if k != "__metadata__"]
    assert names == sorted(names), "tensors must be laid out in sorted-name order"
    for k in names:
        a, b = hdr[k]["data_offsets"]
        assert a == off, k
        off = b
    assert 8 + n + off == len(blob)
    assert Path(out_dir, "config.json").read_bytes() == files["config.json"]
    return blob


# ------------------------------------------------------------------ tests


def test_remote_round_trip_and_minimal_transfer() -> None:
    files = build_repo()
    shard_total = len(files[S1]) + len(files[S2])
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--repo", REPO, "--out", out, "--gap-kb", "0"] + FAST,
                              repo.url, token="s3cret-token")
        assert rc == 0, (rc, so, se)
        check_output(out, files)
        assert "xe-serve --model <main_model_dir> --mtp-weights" in so and "--mtp-k 3" in so
        assert "s3cret-token" not in so + se
        assert all(e["auth"] == "Bearer s3cret-token" for e in repo.log)
        assert not Path(out, "model.safetensors.part").exists()
        assert not Path(out, "model.safetensors.part.state").exists()
        # request audit: whole-file GETs only for index/config, everything else is a 206 range
        for e in repo.log:
            if e["range"] is None:
                assert e["file"] in ("model.safetensors.index.json", "config.json"), e
            else:
                assert e["status"] == 206, e
        sel = {S1: abs_ranges(files[S1], selected), S2: abs_ranges(files[S2], selected)}
        unrel = {S1: abs_ranges(files[S1], lambda k: not selected(k)),
                 S2: abs_ranges(files[S2], lambda k: not selected(k))}
        transferred = 0
        for e in repo.log:
            if e["range"] is None:
                continue
            a, b = e["range"]
            transferred += b - a
            n = struct.unpack("<Q", files[e["file"]][:8])[0]
            if (a, b) in ((0, 8), (8, 8 + n)):
                continue  # header reads
            assert any(sa <= a and b <= sb for sa, sb in sel[e["file"]]) or any(
                # merged run of adjacent selected tensors
                a == sel_a and b <= sel_b for sel_a, sel_b in _merged(sel[e["file"]])), e
            assert not any(a < ub and ua < b for ua, ub in unrel[e["file"]]), e
        assert transferred < shard_total // 10, (transferred, shard_total)
        # adjacent selected tensors were coalesced into fewer requests than tensors
        assert len(data_reqs(repo)) < len(expected_outputs())


def _merged(rs):
    out = []
    for a, b in sorted(rs):
        if out and a == out[-1][1]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def test_dry_run_writes_nothing() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "never")
        rc, so, se = run_tool(["--out", out, "--dry-run"], repo.url)
        assert rc == 0 and not os.path.exists(out), (rc, se)
        assert "plan:" in so and "8 tensors" in so and "range request" in so and S1 in so
        rc, so, se = run_tool(["--dry-run"], repo.url)  # --out not needed
        assert rc == 0
        assert not data_reqs(repo), "dry run must not download tensor bytes"


def test_usage_errors() -> None:
    rc, _, _ = run_tool([])
    assert rc == 2  # --out required
    rc, _, _ = run_tool(["--out", "x", "--chunk-mb", "0"])
    assert rc == 2


def test_local_dir_with_and_without_index() -> None:
    files = build_repo()
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src")
        os.makedirs(src)
        for k, v in files.items():
            Path(src, k).write_bytes(v)
        out = os.path.join(td, "o1")
        rc, so, se = run_tool(["--local-dir", src, "--out", out])  # endpoint unroutable
        assert rc == 0, (so, se)
        check_output(out, files)
        os.remove(os.path.join(src, "model.safetensors.index.json"))
        out2 = os.path.join(td, "o2")
        rc, so, se = run_tool(["--local-dir", src, "--out", out2])
        assert rc == 0, (so, se)
        assert check_output(out2, files) == Path(out, "model.safetensors").read_bytes()
        # truncated local shard fails closed
        hl = struct.unpack("<Q", files[S2][:8])[0]
        Path(src, S2).write_bytes(files[S2][:8 + hl + 40])
        rc, so, se = run_tool(["--local-dir", src, "--out", os.path.join(td, "o3")])
        assert rc == 1 and "truncated" in se, (rc, se)
        assert not os.path.exists(os.path.join(td, "o3", "model.safetensors"))


def test_nested_text_config_and_layer_override() -> None:
    cfg = {"model_type": "glm5", "text_config": {"num_hidden_layers": L}}
    files = build_repo(config=cfg)
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, so, se = run_tool(["--out", os.path.join(td, "a")] + FAST, repo.url)
        assert rc == 0, (so, se)
        check_output(os.path.join(td, "a"), files)
        # config without a layer count needs --layer
        files2 = build_repo(config={"model_type": "glm5"})
    with serve(files2) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "b")] + FAST, repo.url)
        assert rc == 2 and "--layer" in se
        rc, so, se = run_tool(["--out", os.path.join(td, "b"), "--layer", str(L)] + FAST, repo.url)
        assert rc == 0, (so, se)
        # a layer without the NextN marker is rejected
        rc, _, se = run_tool(["--out", os.path.join(td, "c"), "--layer", "3"] + FAST, repo.url)
        assert rc == 2 and "eh_proj.weight" in se
        rc, _, se = run_tool(["--out", os.path.join(td, "d"), "--layer", "99"] + FAST, repo.url)
        assert rc == 2 and "no tensors" in se


def test_resume_after_interruption() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        argv = ["--out", out, "--gap-kb", "0", "--chunk-mb", "0.001", "--retries", "0",
                "--backoff", "0"]
        repo.fail_after = 2 + 2 * 2 + 4  # index, config, 2 header reads x 2 shards, 4 data reads
        rc, so, se = run_tool(argv, repo.url)
        assert rc == 1, (rc, so, se)
        part = Path(out, "model.safetensors.part")
        state = Path(out, "model.safetensors.part.state")
        assert part.exists() and state.exists() and not Path(out, "model.safetensors").exists()
        done = json.loads(state.read_text())["done"]
        assert 0 < len(done) <= 4
        first_ok = {(e["file"], e["range"]) for e in data_reqs(repo) if e["status"] == 206}
        assert len(first_ok) == len(done)
        mark = len(repo.log)
        repo.fail_after = None
        rc, so, se = run_tool(argv, repo.url)
        assert rc == 0, (rc, so, se)
        check_output(out, files)
        second = {(e["file"], e["range"]) for e in data_reqs(repo, mark)}
        assert second and not (second & first_ok), "completed ranges were requested again"
        assert not part.exists() and not state.exists()


def test_resume_with_changed_plan_restarts_cleanly() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        repo.fail_after = 2 + 4 + 3
        rc, _, _ = run_tool(["--out", out, "--gap-kb", "0", "--chunk-mb", "0.001",
                             "--retries", "0", "--backoff", "0"], repo.url)
        assert rc == 1
        repo.fail_after = None
        rc, so, se = run_tool(["--out", out, "--gap-kb", "0"] + FAST, repo.url)  # other chunking
        assert rc == 0, (so, se)
        check_output(out, files)


def test_idempotent_rerun() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "sidecar")
        assert run_tool(["--out", out] + FAST, repo.url)[0] == 0
        before = Path(out, "model.safetensors").read_bytes()
        mark = len(repo.log)
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 0 and "already complete" in so, (so, se)
        assert not data_reqs(repo, mark)
        assert Path(out, "model.safetensors").read_bytes() == before
        # a corrupted-size output is detected and rebuilt
        Path(out, "model.safetensors").write_bytes(before[:-1])
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 0
        assert Path(out, "model.safetensors").read_bytes() == before


def test_short_read_fails_closed() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        repo.mode = "short"
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 1, (so, se)
        assert not os.path.exists(os.path.join(out, "model.safetensors"))
        assert not data_reqs(repo) == [], "the data read must have been attempted"


def test_bad_content_range_fails_closed() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        repo.mode = "bad_cr"
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 1 and "Content-Range" in se, (rc, se)
        assert not os.path.exists(os.path.join(out, "model.safetensors"))


def test_server_ignoring_range_fails_closed() -> None:
    files = build_repo()
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        repo.mode = "ignore_range"
        out = os.path.join(td, "sidecar")
        rc, so, se = run_tool(["--out", out] + FAST, repo.url)
        assert rc == 1 and "Range ignored" in se, (rc, se)
        assert not os.path.exists(os.path.join(out, "model.safetensors"))
        ranged = [e for e in repo.log if e["range"]]
        assert len(ranged) == 1, "a Range-ignoring server must not be retried"


def test_missing_marker_tensor_fails_closed() -> None:
    s1 = [t for t in SHARD1 if t[0] != P + "eh_proj.weight"]
    files = build_repo(shard1=s1)
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 2 and "eh_proj.weight" in se
        assert not data_reqs(repo)


def test_duplicate_after_normalization_fails_closed() -> None:
    dup = (ALT + "enorm.weight", "BF16", [8])  # same tensor as P + "enorm.weight"
    files = build_repo(shard2=SHARD2 + [dup])
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 2 and "duplicate" in se, (rc, se)
        assert not os.path.exists(os.path.join(td, "o"))


def test_size_and_dtype_mismatch_fail_closed() -> None:
    bad_size = [(P + "eh_proj.weight", "BF16", [4, 8], b"\0" * 10)] + SHARD1[2:]
    files = build_repo(shard1=bad_size)
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 1 and "needs 64" in se, (rc, se)
    bad_dtype = [SHARD1[1], (P + "weird.weight", "F64", [2], b"\0" * 16)]
    files = build_repo(shard1=bad_dtype, shard2=[SHARD2[1]])
    with serve(files) as repo, tempfile.TemporaryDirectory() as td:
        rc, _, se = run_tool(["--out", os.path.join(td, "o")] + FAST, repo.url)
        assert rc == 1 and "unsupported dtype" in se, (rc, se)


def test_make_requests_coalescing_and_chunking() -> None:
    def t(a, b):
        return {"abs_start": a, "abs_end": b}

    st = {"s": [t(0, 10), t(10, 20), t(25, 30), t(1000, 1010), t(2000, 2500)]}
    r = tool.make_requests(st, gap=0, chunk=10**6)
    assert [(x["a"], x["b"]) for x in r] == [(0, 20), (25, 30), (1000, 1010), (2000, 2500)]
    r = tool.make_requests(st, gap=5, chunk=10**6)
    assert [(x["a"], x["b"]) for x in r] == [(0, 30), (1000, 1010), (2000, 2500)]
    r = tool.make_requests(st, gap=100000, chunk=1100)
    assert [(x["a"], x["b"]) for x in r] == [(0, 1010), (2000, 2500)]
    r = tool.make_requests(st, gap=0, chunk=200)  # oversize tensor split, never merged
    assert [(x["a"], x["b"]) for x in r][-3:] == [(2000, 2200), (2200, 2400), (2400, 2500)]
    assert all(x["b"] - x["a"] <= 200 for x in r)


def test_header_layout_helper() -> None:
    ts = [{"name": "b", "dtype": "F32", "shape": [3], "nbytes": 12},
          {"name": "a", "dtype": "BF16", "shape": [2, 2], "nbytes": 8}]
    prefix, size = tool.build_out_header(ts)
    n = struct.unpack("<Q", prefix[:8])[0]
    assert size == 20 and len(prefix) == 8 + n and n % 8 == 0
    hdr = json.loads(prefix[8:])
    assert hdr["a"]["data_offsets"] == [0, 8] and hdr["b"]["data_offsets"] == [8, 20]


def main() -> int:
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok {name}")
    print("test_extract_glm5_mtp_sidecar: ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
