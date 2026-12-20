"""Offline byte-level losslessness check for the multimodal path (no network).

Covers: raw image bytes survive Add (blob + SQLite refs), Search returns the
original bytes inside image_url data URIs, restart replay, graph on/off,
query-image search, the img_max cap, and the on-disk blob contents.

Run: python tests/test_multimodal_lossless.py
"""
import base64
import hashlib
import importlib.util
import os
import random
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

svc = str(Path(__file__).resolve().parents[1] / "service")
work = tempfile.mkdtemp()
sys.path.insert(0, svc)
os.environ.update(
    AML_TOKEN="t0k",
    AML_EMB_BUDGET_YUAN="0",
    AML_SEARCH_LOG=os.path.join(work, "search_log.jsonl"),
    AML_GRAPH="1",
    DASHSCOPE_API_KEY="offline",
)
for key in ("AML_CFG", "AML_CFG_MM", "AML_MM", "AML_BLOBS"):
    os.environ.pop(key, None)

import dashscope


def fake_embed(texts, kind="document", workers=8):
    out = []
    for text in texts:
        seed = int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)
        vec = np.random.default_rng(seed).standard_normal(dashscope.EMB_DIM)
        out.append((vec / np.linalg.norm(vec)).astype(np.float32))
    sparse = [{word: 1.0 for word in text.lower().split()[:20]} for text in texts]
    return (np.stack(out) if out else np.zeros((0, dashscope.EMB_DIM), np.float32)), sparse


def no_net(*args, **kwargs):
    raise RuntimeError("network call in offline test")


dashscope.embed = fake_embed
dashscope.chat = dashscope.chat_cached = dashscope.rerank = no_net

from fastapi.testclient import TestClient  # noqa: E402

H = {"Authorization": "Token t0k"}
T0 = 1_733_000_000_000


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def make_image(fmt: str, width: int, height: int, seed: int) -> bytes:
    rng = random.Random(seed)
    raw = bytes(rng.randrange(256) for _ in range(width * height * 3))
    image = Image.frombytes("RGB", (width, height), raw)
    buf = BytesIO()
    if fmt == "JPEG":
        image.save(buf, format="JPEG", quality=90)
    elif fmt == "WEBP":
        image.save(buf, format="WEBP", quality=90)
    else:
        image.save(buf, format="PNG")
    return buf.getvalue()


def load(name: str, db: str, graph: bool):
    os.environ["AML_DB"] = db
    os.environ["AML_GRAPH"] = "1" if graph else "0"
    spec = importlib.util.spec_from_file_location(name, os.path.join(svc, "server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return TestClient(mod.app), mod


def image_parts(response: dict):
    found = []
    for item in response.get("data", []):
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                prefix, b64 = url.split(",", 1)
                found.append((item.get("id"), prefix, base64.b64decode(b64)))
    return found


def text_of(response: dict) -> str:
    chunks = []
    for item in response.get("data", []):
        content = item.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            chunks.extend(str(part.get("text", "")) for part in content if part.get("type") == "text")
    return "\n".join(chunks)


# ---------------------------------------------------------------- images
img1 = make_image("PNG", 64, 48, 1)
img2 = make_image("JPEG", 80, 60, 2)
img3 = make_image("WEBP", 72, 52, 3)
originals = [img1, img2, img3]
shas = {sha(img) for img in originals}

db = os.path.join(work, "a", "mem.sqlite")
on_c, _on = load("lossless_on", db, True)

add = {
    "request_id": "lossless-1",
    "user_id": "lossless-u",
    "session_id": "lossless-s",
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "I took three pictures on my trip: my cat, the coffee poster and the museum menu."},
                {"type": "image_url", "image_url": {"url": data_uri(img1, "image/png")}},
                {"type": "image_url", "image_url": {"url": data_uri(img2, "image/jpeg")}},
                {"type": "image_url", "image_url": {"url": data_uri(img3, "image/webp")}},
            ],
            "timestamp": T0,
        },
        {"role": "assistant", "content": "Lovely photos.", "timestamp": T0 + 1000},
    ],
}
resp = on_c.post("/add", json=add, headers=H)
assert resp.status_code == 200, resp.text

# on-disk blobs are content-addressed copies of the exact original bytes
for raw in originals:
    blob = Path(work) / "a" / "blobs" / sha(raw)[:2] / sha(raw)
    assert blob.exists() and blob.read_bytes() == raw, "blob differs from the added image"
print("blobs: byte-identical originals on disk")

query = {"query": "What pictures did I show you from my trip?", "user_id": "lossless-u", "top_k": 20}
r = on_c.post("/search", json=query, headers=H)
assert r.status_code == 200, r.text
got = image_parts(r.json())
assert got, "expected image parts in a multimodal response"
assert all(sha(raw) in shas for _, _, raw in got), "search returned unknown image bytes"
assert {sha(raw) for _, _, raw in got} == shas, f"missing images: {shas ^ {sha(raw) for _, _, raw in got}}"
assert all(part[1].startswith("data:image/") for part in got)
assert "coffee poster" in text_of(r.json())
print("search: 3/3 images returned byte-identical; text windows present")

# query image: the exactly matching image must be returned too
q_img = {
    "query": [
        {"type": "text", "text": "Which photo is this?"},
        {"type": "image_url", "image_url": {"url": data_uri(img2, "image/jpeg")}},
    ],
    "user_id": "lossless-u",
    "top_k": 5,
}
rq = on_c.post("/search", json=q_img, headers=H)
assert rq.status_code == 200, rq.text
images_q = image_parts(rq.json())
assert any(sha(raw) == sha(img2) for _, _, raw in images_q), "query image not matched back"
assert all(sha(raw) in shas for _, _, raw in images_q)
print("query-image search: matching image bytes returned")

# restart replay (same DB and blobs)
again_c, _again = load("lossless_again", db, True)
r2 = again_c.post("/search", json=query, headers=H)
assert r2.status_code == 200, r2.text
got2 = image_parts(r2.json())
assert {sha(raw) for _, _, raw in got2} == shas
assert all(a[2] == b[2] for a, b in zip(sorted(got, key=lambda x: x[0]), sorted(got2, key=lambda x: x[0]))), "image bytes changed after restart"
print("restart replay: image bytes identical")

# graph selection on vs off: image evidence must be unchanged
off_c, _off = load("lossless_off", db, False)
for name, body in [("text", query), ("query-image", q_img)]:
    on_resp = on_c.post("/search", json=body, headers=H).json()
    off_resp = off_c.post("/search", json=body, headers=H).json()
    on_shas = {sha(raw) for _, _, raw in image_parts(on_resp)}
    off_shas = {sha(raw) for _, _, raw in image_parts(off_resp)}
    assert on_shas == off_shas, f"graph changed {name} image set: {on_shas} != {off_shas}"
print("graph on/off: identical image sets for text and query-image searches")

# img_max cap: 15 distinct images in one message -> at most 12 returned, all byte-exact
window_imgs = [make_image("PNG", 24, 18, 100 + i) for i in range(15)]
parts = [{"type": "text", "text": "Fifteen tiny test frames."}]
for raw in window_imgs:
    parts.append({"type": "image_url", "image_url": {"url": data_uri(raw, "image/png")}})
cap_add = {
    "request_id": "lossless-cap",
    "user_id": "lossless-cap-u",
    "session_id": "lossless-cap-s",
    "messages": [{"role": "user", "content": parts, "timestamp": T0}],
}
assert on_c.post("/add", json=cap_add, headers=H).status_code == 200
rc = on_c.post("/search", json={"query": "Show me the tiny test frames.", "user_id": "lossless-cap-u", "top_k": 100}, headers=H)
assert rc.status_code == 200, rc.text
cap_imgs = image_parts(rc.json())
sent = {sha(raw) for raw in window_imgs}
assert len(cap_imgs) == 12, f"expected img_max=12 images, got {len(cap_imgs)}"
assert all(sha(raw) in sent for _, _, raw in cap_imgs)
print("img_max cap: 12/15 returned (documented cap), all byte-exact")

print("multimodal byte-lossless test: OK")
