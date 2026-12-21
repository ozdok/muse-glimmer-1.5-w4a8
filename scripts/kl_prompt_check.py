#!/usr/bin/env python3
"""Long-prompt teacher-forced KL check comparing served configs on identical token support.

Uses vLLM's /inference/v1/generate endpoint (start server with --enable-scale-out) with
sampling_params.prompt_logprob_token_ids so every candidate scores the EXACT same top-K
support chosen by the reference server (same coarsened KL lower-bound estimator as
muse-glimmer-1.5-30b-rtx3090/bench/kl_ref.py).

Usage:
  kl_prompt_check.py build --out corpus.json
  kl_prompt_check.py record --corpus corpus.json --k 20 --out ref.npz
  kl_prompt_check.py compare --corpus corpus.json --ref ref.npz --label NAME --out cand.npz
  kl_prompt_check.py report ref.npz cand1.npz cand2.npz ...
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np

BASE = os.environ.get("BASE", "http://127.0.0.1:8030").rstrip("/")
MODEL = os.environ.get("MODEL", "muse-glimmer-1.5-30b")
EPS = 1e-12


def post(path: str, body: dict, timeout: int = 1200) -> dict:
    req = urllib.request.Request(
        BASE + path,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:1500]
        raise RuntimeError(f"POST {path} -> HTTP {e.code}: {detail}") from None


def tokenize(text: str) -> list[int]:
    r = post("/tokenize", {"model": MODEL, "prompt": text})
    return r["tokens"]


def generate(ids: list[int], sp: dict) -> dict:
    return post(
        "/inference/v1/generate",
        {
            "model": MODEL,
            "token_ids": ids,
            "output_mode": "tokens",
            "sampling_params": {
                "max_tokens": 1,
                "temperature": 0.0,
                "detokenize": False,
                **sp,
            },
        },
    )


def rows_of(plp: list, ids: list[int]) -> list[dict[int, tuple[float, int | None]]]:
    out = []
    for j in range(1, len(ids)):
        d = plp[j] or {}
        out.append({int(k): (v["logprob"], v.get("rank")) for k, v in d.items()})
    return out


def cmd_build(a: argparse.Namespace) -> None:
    """Build a diverse, non-repetitive ~20K-token multi-doc corpus from local repo files + bench/texts.py."""
    repo = a.repo
    docs = []

    # 1. Mixed prose / math / news / json / spanish / code from bench/texts.py
    sys.path.insert(0, os.path.join(repo, "bench"))
    from texts import PASSAGES  # type: ignore

    mixed = "\n\n---\n\n".join(f"[{k.upper()}]\n{v}" for k, v in PASSAGES.items())
    # Repeat with small headers to get ~2.5K tokens covering all 6 domains
    t_mixed = tokenize(mixed)
    docs.append({"name": "mixed_texts", "slice": "prose", "ids": t_mixed})

    # 2. Real technical prose: README.md + REPORT.md (truncated cleanly if huge)
    prose_parts = []
    for rel in ("README.md", "REPORT.md", "notes/quality.md"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            prose_parts.append(f"# FILE: {rel}\n" + open(p, encoding="utf-8", errors="replace").read())
    prose_ids = tokenize("\n\n".join(prose_parts))[:8192]
    docs.append({"name": "repo_docs_8k", "slice": "prose", "ids": prose_ids})

    # 3. Real Python/Triton code: muse_pov.py + cear.py + humming.py (first 8192 tokens)
    code_parts = []
    for rel in ("patches/pov/muse_pov.py", "patches/pov/cear.py", "patches/w4a8/humming.py"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            code_parts.append(f"# FILE: {rel}\n" + open(p, encoding="utf-8", errors="replace").read())
    code_ids = tokenize("\n\n".join(code_parts))[:8192]
    docs.append({"name": "repo_code_8k", "slice": "code", "ids": code_ids})

    # 4. Long single-context document (~16K tokens, tests multi-chunk KV + 104 residual hops at depth)
    long_parts = [mixed]
    for rel in ("REPORT.md", "patches/pov/muse_pov.py", "patches/w4a8/humming.py", "README.md", "patches/pov/cear.py"):
        p = os.path.join(repo, rel)
        if os.path.exists(p):
            long_parts.append(f"\n\n===== {rel} =====\n" + open(p, encoding="utf-8", errors="replace").read())
    long_ids = tokenize("".join(long_parts))[:16384]
    docs.append({"name": "long_mixed_16k", "slice": "long16k", "ids": long_ids})

    total = sum(len(d["ids"]) for d in docs)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(docs, f)
    print(f"wrote {a.out}: {len(docs)} docs, {total:,} total tokens")
    for d in docs:
        print(f"  {d['name']:18s} slice={d['slice']:8s} tokens={len(d['ids']):,}")


def cmd_record(a: argparse.Namespace) -> None:
    docs = json.load(open(a.corpus, encoding="utf-8"))
    K = a.k
    tid_l, tlp_l, tgt_l, rank_l, off = [], [], [], [], [0]
    slices, names, doc_len = [], [], []
    t0 = time.time()
    for d in docs:
        ids = d["ids"]
        r = generate(ids, {"prompt_logprobs": K})
        rows = rows_of(r["prompt_logprobs"], ids)
        R = len(rows)
        tid = np.full((R, K), -1, np.int32)
        tlp = np.full((R, K), -np.inf, np.float32)
        tgt = np.empty(R, np.float32)
        rk = np.full(R, -1, np.int32)
        for j, row in enumerate(rows):
            y = ids[j + 1]
            # sort by logprob descending, keep top K
            items = sorted(row.items(), key=lambda kv: kv[1][0], reverse=True)[:K]
            for c, (tok, (lp, _)) in enumerate(items):
                tid[j, c] = tok
                tlp[j, c] = lp
            if y in row:
                tgt[j] = row[y][0]
                rk[j] = row[y][1] if row[y][1] is not None else -1
            else:
                tgt[j] = -np.inf
        tid_l.append(tid)
        tlp_l.append(tlp)
        tgt_l.append(tgt)
        rank_l.append(rk)
        off.append(off[-1] + R)
        slices.append(d["slice"])
        names.append(d["name"])
        doc_len.append(R)
        print(f"  recorded {d['name']:18s} rows={R:,} ({time.time()-t0:.1f}s)")

    np.savez_compressed(
        a.out,
        k=np.int32(K),
        off=np.array(off, np.int64),
        tid=np.concatenate(tid_l, axis=0),
        tlp=np.concatenate(tlp_l, axis=0),
        tgt=np.concatenate(tgt_l, axis=0),
        rank=np.concatenate(rank_l, axis=0),
        slices=np.array(slices),
        names=np.array(names),
        doc_len=np.array(doc_len, np.int64),
    )
    print(f"wrote {a.out} ({off[-1]:,} scored token positions, {time.time()-t0:.1f}s)")


def compute_row_metrics(
    ids: list[int],
    ref_tid: np.ndarray,
    ref_tlp: np.ndarray,
    ref_tgt: np.ndarray,
    q_top: np.ndarray,
    q_tgt: np.ndarray,
    srv_top1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(ids[1:], np.int64)
    rid = ref_tid.astype(np.int64)
    p_top = ref_tlp.astype(np.float64)
    in_top = (rid == y[:, None]).any(1)
    pk = np.exp(p_top)
    qk = np.exp(q_top)
    kl = (pk * (p_top - q_top)).sum(1)
    extra = ~in_top
    p_y = np.exp(ref_tgt.astype(np.float64))
    q_y = np.exp(q_tgt)
    kl += np.where(extra, p_y * (ref_tgt - q_tgt), 0.0)
    p_tail = 1.0 - pk.sum(1) - np.where(extra, p_y, 0.0)
    q_tail = 1.0 - qk.sum(1) - np.where(extra, q_y, 0.0)
    pt = np.maximum(p_tail, EPS)
    qt = np.maximum(q_tail, EPS)
    kl += np.where(p_tail > EPS, pt * (np.log(pt) - np.log(qt)), 0.0)
    kl = np.maximum(kl, 0.0)
    rmass = pk.sum(1) + np.where(extra, p_y, 0.0)
    nll_ref = -ref_tgt.astype(np.float64)
    nll_srv = -q_tgt
    dlp = np.abs(ref_tgt.astype(np.float64) - q_tgt)
    top1 = (srv_top1 == rid[:, 0]).astype(np.float64)
    return kl, dlp, top1, nll_ref, nll_srv, rmass


def cmd_compare(a: argparse.Namespace) -> None:
    docs = json.load(open(a.corpus, encoding="utf-8"))
    ref = np.load(a.ref, allow_pickle=False)
    off = ref["off"]
    ref_tid_all = ref["tid"]
    ref_tlp_all = ref["tlp"]
    ref_tgt_all = ref["tgt"]
    K = int(ref["k"])

    kl_l, dlp_l, top1_l, nr_l, ns_l, rm_l = [], [], [], [], [], []
    t0 = time.time()
    for i, d in enumerate(docs):
        ids = d["ids"]
        a0, a1 = int(off[i]), int(off[i + 1])
        rtid = ref_tid_all[a0:a1]
        rtlp = ref_tlp_all[a0:a1]
        rtgt = ref_tgt_all[a0:a1]
        R = len(ids) - 1
        assert R == a1 - a0

        r = generate(ids, {"prompt_logprobs": 1, "prompt_logprob_token_ids": rtid[:, :K].tolist()})
        rows = rows_of(r["prompt_logprobs"], ids)
        q_top = np.load(io.BytesIO(base64.b64decode(r["prompt_token_id_logprobs"])), allow_pickle=False).astype(np.float64)
        assert q_top.shape == (R, K), (q_top.shape, R, K)
        q_tgt = np.array([row[ids[j + 1]][0] for j, row in enumerate(rows)], np.float64)
        srv_top1 = np.array([min(row.items(), key=lambda kv: kv[1][1] or (1 << 30))[0] for row in rows], np.int64)

        kl, dlp, top1, nr, ns, rm = compute_row_metrics(ids, rtid, rtlp, rtgt, q_top, q_tgt, srv_top1)
        kl_l.append(kl)
        dlp_l.append(dlp)
        top1_l.append(top1)
        nr_l.append(nr)
        ns_l.append(ns)
        rm_l.append(rm)
        print(
            f"  [{a.label}] {d['name']:16s} rows={R:,} KL={kl.mean()*1e3:6.3f}e-3 "
            f"|dlp|={np.nanmean(dlp):.5f} top1={top1.mean()*100:5.2f}% "
            f"nll={ns.mean():.4f} (ref {np.nanmean(nr):.4f}) ({time.time()-t0:.1f}s)",
            flush=True,
        )

    np.savez_compressed(
        a.out,
        label=np.array(a.label),
        k=np.int32(K),
        off=off,
        names=ref["names"],
        slices=ref["slices"],
        kl=np.concatenate(kl_l),
        dlp=np.concatenate(dlp_l),
        top1=np.concatenate(top1_l),
        nll_ref=np.concatenate(nr_l),
        nll_srv=np.concatenate(ns_l),
        rmass=np.concatenate(rm_l),
    )
    print(f"wrote {a.out}")


def cmd_report(a: argparse.Namespace) -> None:
    print(f"{'config':18s} {'slice':16s} {'rows':>7s} {'KL(e-3)':>9s} {'|dlp|':>8s} {'p99|dlp|':>9s} {'top1%':>7s} {'dNLL':>8s} {'ref_m':>7s}")
    print("-" * 102)
    for path in a.files:
        d = np.load(path, allow_pickle=False)
        lbl = str(d["label"])
        off = d["off"]
        names = [str(x) for x in d["names"]]
        kl, dlp, top1, nr, ns, rm = d["kl"], d["dlp"], d["top1"], d["nll_ref"], d["nll_srv"], d["rmass"]

        def row(tag: str, s: slice | np.ndarray) -> None:
            k_m = np.nanmean(kl[s]) * 1e3
            d_m = np.nanmean(dlp[s])
            d_99 = np.nanpercentile(dlp[s], 99)
            t_m = np.mean(top1[s]) * 100
            dn = np.nanmean(ns[s] - nr[s])
            r_m = np.mean(rm[s])
            cnt = int(len(kl[s]))
            print(f"{lbl:18s} {tag:16s} {cnt:7,d} {k_m:9.3f} {d_m:8.5f} {d_99:9.4f} {t_m:6.2f}% {dn:+8.5f} {r_m:7.4f}")

        row("ALL", slice(None))
        for i, name in enumerate(names):
            a0, a1 = int(off[i]), int(off[i + 1])
            row(name, slice(a0, a1))
            if name == "long_mixed_16k":
                # Depth buckets inside the 16K single document
                L = a1 - a0
                for b0, b1, bt in ((0, 2048, "  0-2k"), (2048, 8192, "  2-8k"), (8192, L, "  8-16k")):
                    if b0 < L:
                        row(bt, slice(a0 + b0, a0 + min(b1, L)))
        print("-" * 102)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build")
    pb.add_argument("--repo", default=os.environ.get("BASE_REPO_DIR", "../muse-glimmer-1.5-30b-rtx3090"))
    pb.add_argument("--out", required=True)
    pr = sub.add_parser("record")
    pr.add_argument("--corpus", required=True)
    pr.add_argument("--k", type=int, default=20)
    pr.add_argument("--out", required=True)
    pc = sub.add_parser("compare")
    pc.add_argument("--corpus", required=True)
    pc.add_argument("--ref", required=True)
    pc.add_argument("--label", required=True)
    pc.add_argument("--out", required=True)
    prep = sub.add_parser("report")
    prep.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"build": cmd_build, "record": cmd_record, "compare": cmd_compare, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
