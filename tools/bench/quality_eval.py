#!/usr/bin/env python3
"""Quantitative Accuracy & Distribution-Loss Suite for pico-dgx-ds4.

Measures three complementary quality/loss metrics against the lossless baseline:
  1. Teacher-forced next-token distribution divergence across 32 fixed (prompt, prefix) states:
       - Mean KL(P_ref || P_cur) in nats/tok over top-20 logprobs (+ tail mass)
       - Teacher-forced Top-1 greedy token agreement (%)
       - Mean |delta logprob| on the reference top-1 token
  2. 40-item deterministic benchmark (16 Math/GSM, 12 Code/CS, 12 Logic/Science):
       - Task accuracy (score / 40, %)
       - Exact sequence match vs lossless reference (/ 40)
       - Optional --bg N concurrent background streams (to exercise batch-only switches like DSGB10_OEA)
  3. 24K-token 4-needle-in-a-haystack (NIAH) retrieval check (/ 4 needles).

Usage:
  DSGB10_KEY_FILE=... python3 tools/bench/quality_eval.py URL ref  /tmp/qeval_ref.json
  DSGB10_KEY_FILE=... python3 tools/bench/quality_eval.py URL eval /tmp/qeval_ref.json [--bg 0] [--out res.json]
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request

MODEL = os.environ.get("DSGB10_MODEL", "DeepSeek-V4.1-Flash-1017")


def load_key():
    kf = os.environ.get("DSGB10_KEY_FILE", "")
    if kf and os.path.exists(kf):
        return open(kf).read().strip()
    return os.environ.get("OPENAI_API_KEY", "none")


KEY = load_key()

# 40 deterministic, verifiable problems (16 Math, 12 Code/CS, 12 Logic/Science).
# Every answer is checked via exact final-answer token/regex matching.
TASKS = [
    # --- 16 Math / GSM / Number Theory ---
    ("M01", "Compute 37 * 43 + 29 * 19. End your reply with ANS=<integer>.", r"ANS=\s*2142\b"),
    ("M02", "A store sells notebooks at $7 each and pens at $3 each. Alice buys 9 notebooks and 14 pens, paying with two $100 bills. How much change does she receive? End with ANS=<integer>.", r"ANS=\s*95\b"),
    ("M03", "Find the sum of all prime numbers strictly between 20 and 50. End with ANS=<integer>.", r"ANS=\s*251\b"),
    ("M04", "A train travels 180 km at 60 km/h and then 240 km at 80 km/h. What is its average speed in km/h for the whole trip? End with ANS=<integer>.", r"ANS=\s*70\b"),
    ("M05", "If f(x) = 3x^2 - 5x + 7, compute f(6) - f(-2). End with ANS=<integer>.", r"ANS=\s*56\b"),
    ("M06", "How many positive divisors does 360 have? End with ANS=<integer>.", r"ANS=\s*24\b"),
    ("M07", "Find the remainder when 2^20 is divided by 17. End with ANS=<integer>.", r"ANS=\s*16\b"),
    ("M08", "In an arithmetic progression, the 3rd term is 14 and the 11th term is 46. Find the sum of the first 12 terms. End with ANS=<integer>.", r"ANS=\s*336\b"),
    ("M09", "A rectangle has perimeter 68 and area 240. What is the length of its diagonal? End with ANS=<integer>.", r"ANS=\s*26\b"),
    ("M10", "Three machines produce widgets at rates of 12, 15, and 20 per hour. Working together, how many minutes does it take them to produce 235 widgets? End with ANS=<integer>.", r"ANS=\s*300\b"),
    ("M11", "Solve for positive integer x: x^3 - 4x^2 - 11x + 30 = 0, and return the product of all positive roots. End with ANS=<integer>.", r"ANS=\s*10\b"),
    ("M12", "How many 4-digit numbers formed using digits {1,2,3,4,5} without repetition are divisible by 5? End with ANS=<integer>.", r"ANS=\s*24\b"),
    ("M13", "Compute the greatest common divisor of 1547 and 560. End with ANS=<integer>.", r"ANS=\s*7\b"),
    ("M14", "A tank is 2/5 full. After adding 42 liters, it becomes 3/4 full. What is the full capacity of the tank in liters? End with ANS=<integer>.", r"ANS=\s*120\b"),
    ("M15", "Find the coefficient of x^3 in the expansion of (2x - 3)^5. End with ANS=<integer>.", r"ANS=\s*720\b"),
    ("M16", "What is the 14th Fibonacci number when F_0 = 0, F_1 = 1? End with ANS=<integer>.", r"ANS=\s*377\b"),
    # --- 12 Code / Systems / Algorithms ---
    ("C01", "In Python, what does sum(i * i for i in range(1, 11) if i % 2 == 1) evaluate to? End with ANS=<integer>.", r"ANS=\s*165\b"),
    ("C02", "In C on a 64-bit LP64 Linux target, struct S { char a; double b; char c; int d; }; what is sizeof(struct S) in bytes under standard alignment? End with ANS=<integer>.", r"ANS=\s*24\b"),
    ("C03", "What is the exact integer value of ((0x5A ^ 0x3C) << 2) + (0xFF & 0x1B)? End with ANS=<integer>.", r"ANS=\s*423\b"),
    ("C04", "A complete binary tree has 1000 nodes. How many leaf nodes (nodes with 0 children) does it have? End with ANS=<integer>.", r"ANS=\s*500\b"),
    ("C05", "Consider Python code: a=[3,1,4,1,5,9,2,6]; out=0\nfor i in range(len(a)):\n  for j in range(i+1,len(a)):\n    if a[i] > a[j]: out += 1\nWhat is out (the inversion count)? End with ANS=<integer>.", r"ANS=\s*9\b"),
    ("C06", "In IEEE-754 bfloat16 (1 sign bit, 8 exponent bits, 7 fraction bits), what is the exact decimal step size (1 ULP) between 16.0 and the next larger representable bfloat16 number? End with ANS=<decimal>.", r"ANS=\s*0\.125\b"),
    ("C07", "An NVFP4 E2M1 weight tensor has shape [5120, 576] with 1 ue8m0 scale byte per 32 weights. How many total bytes do weights + scales occupy? End with ANS=<integer>.", r"ANS=\s*1566720\b"),
    ("C08", "On a 4-rank ring All-Reduce (Reduce-Scatter + All-Gather) of a 160 MiB buffer, how many MiB does each rank send over the network in total across both phases? End with ANS=<integer>.", r"ANS=\s*240\b"),
    ("C09", "What is the minimum number of comparisons needed in the worst case by binary search to find a key in a sorted array of 2000 elements (i.e. ceil(log2(2001)))? End with ANS=<integer>.", r"ANS=\s*11\b"),
    ("C10", "Given adjacency edges of a DAG with weights: 0->1(4), 0->2(2), 2->1(1), 1->3(5), 2->3(8), 3->4(3), what is the shortest path distance from 0 to 4? End with ANS=<integer>.", r"ANS=\s*11\b"),
    ("C11", "In Python, what does len(set('mississippi') ^ set('bananas')) evaluate to? End with ANS=<integer>.", r"ANS=\s*6\b"),
    ("C12", "How many distinct topological orderings exist for a 4-node graph with directed edges 1->2, 1->3, 2->4, 3->4? End with ANS=<integer>.", r"ANS=\s*2\b"),
    # --- 12 Logic / Science / Architecture ---
    ("L01", "Five boxes are labeled A,B,C,D,E in a row. C is immediately to the left of A; E is at one of the ends; B is between D and C; E is next to D. Which box is at index 1 (1-based from left to right)? End with ANS=<letter>.", r"ANS=\s*E\b"),
    ("L02", "A fair coin is tossed 6 times. What is the numerator of the reduced fraction representing the probability of getting exactly 4 heads? End with ANS=<integer>.", r"ANS=\s*15\b"),
    ("L03", "At 3:20 on an analog 12-hour clock, what is the acute angle in degrees between the hour hand and the minute hand? End with ANS=<integer>.", r"ANS=\s*20\b"),
    ("L04", "How many valence electrons are in a neutral ground-state silicon (Si, atomic number 14) atom? End with ANS=<integer>.", r"ANS=\s*4\b"),
    ("L05", "A 200 Gbps network link with 0% protocol overhead transfers 7.5 GB (decimal gigabytes, 7.5e9 bytes). How many milliseconds does it take? End with ANS=<integer>.", r"ANS=\s*300\b"),
    ("L06", "In a room of 30 people, each person shakes hands with every other person exactly once. How many handshakes occur? End with ANS=<integer>.", r"ANS=\s*435\b"),
    ("L07", "If log_2(x) + log_2(x - 6) = 4 for x > 6, what is x? End with ANS=<integer>.", r"ANS=\s*8\b"),
    ("L08", "A cache has capacity 64 KiB, line size 64 bytes, and is 8-way set associative. How many sets does it have? End with ANS=<integer>.", r"ANS=\s*128\b"),
    ("L09", "Two resistors of 12 ohms and 6 ohms are connected in parallel, and then in series with a 5-ohm resistor across a 27V ideal source. What is the total current in amperes? End with ANS=<integer>.", r"ANS=\s*3\b"),
    ("L10", "How many edges does a 5-dimensional hypercube graph Q_5 have? End with ANS=<integer>.", r"ANS=\s*80\b"),
    ("L11", "In modular arithmetic, find the unique integer x in {0..22} such that 7 * x == 1 (mod 23). End with ANS=<integer>.", r"ANS=\s*10\b"),
    ("L12", "A committee of 4 is chosen from 5 men and 4 women, and must contain at least 3 women. How many distinct committees are possible? End with ANS=<integer>.", r"ANS=\s*21\b"),
]

# 8 diverse multi-domain seed prompts for generating 32 teacher-forced logprob states (4 offsets per prompt).
TF_PROMPTS = [
    "Derive the closed-form sum of i * 2^i for i=1..n by differentiating the geometric series, showing every algebraic step.",
    "Write an idiomatic C++20 lock-free SPSC ring buffer using std::atomic_ref and cache-line alignment.",
    "请从内存带宽、集合通信延迟与路由专家稀疏性三个维度，定量分析四节点张量并行推理的性能边界。",
    "Implement Tarjan's strongly connected components algorithm in Python with type annotations and complexity analysis.",
    "Prove that the square root of 6 is irrational using prime factorization, and generalize to non-square integers.",
    "Explain how RoCEv2 PFC and ECN congestion control interact on a switchless dual-rail GPU ring.",
    "Write a CUDA warp-level reduction helper using __shfl_xor_sync that finds both the maximum value and its lowest lane index.",
    "请推导稀疏混合专家（MoE）模型在批大小为 R 时，被激活专家并集期望规模的次线性增长公式。",
]


def api_call(url, messages, max_tokens=256, thinking=False, logprobs=False, top_logprobs=0):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "chat_template_kwargs": {"thinking": thinking},
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        raw = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    return raw, dt


def build_niah_prompt():
    filler = (
        "Distributed tensor-parallel execution partitions attention heads and feed-forward columns across ranks "
        "while synchronizing activations through ring all-gather and reduce-scatter primitives over RDMA verbs. "
    )
    chunks = [filler * 38 for _ in range(20)]  # ~24K tokens total
    needles = [
        (2, "REGISTER_ALPHA_CODE = 739184", "739184"),
        (7, "REGISTER_BETA_CODE = 482905", "482905"),
        (13, "REGISTER_GAMMA_CODE = 916327", "916327"),
        (18, "REGISTER_DELTA_CODE = 205841", "205841"),
    ]
    for idx, text, _ in needles:
        chunks[idx] += f"\n[ARCHIVE FACT: {text}]\n"
    prompt = "\n".join(chunks) + (
        "\nQuestion: List the exact 6-digit integer values of REGISTER_ALPHA_CODE, REGISTER_BETA_CODE, "
        "REGISTER_GAMMA_CODE, and REGISTER_DELTA_CODE in order."
    )
    return prompt, [ans for _, _, ans in needles]


def start_bg_workers(url, bg_streams):
    stop_bg = threading.Event()
    bg_threads = []
    if bg_streams > 0:
        def bg_worker(idx):
            n = 0
            while not stop_bg.is_set():
                p = f"[BG_{idx}_{n}] Write a detailed C++ implementation of algorithm #{(idx*7+n)%19} (red-black tree, B-tree, suffix array, or Dinic max-flow) with comments."
                try:
                    api_call(url, [{"role": "user", "content": p}], max_tokens=256, thinking=False)
                except Exception:
                    break
                n += 1
        for i in range(bg_streams):
            t = threading.Thread(target=bg_worker, args=(i,), daemon=True)
            t.start()
            bg_threads.append(t)
        time.sleep(0.5)
    return stop_bg, bg_threads


def stop_bg_workers(stop_bg, bg_threads):
    stop_bg.set()
    for t in bg_threads:
        t.join(timeout=30)


def eval_tasks(url, bg_streams=0):
    results = {}
    t0 = time.perf_counter()
    workers = 8 if bg_streams > 0 else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(api_call, url, [{"role": "user", "content": q}], 384, False): (tid, pat)
            for tid, q, pat in TASKS
        }
        for fut in concurrent.futures.as_completed(futs):
            tid, pat = futs[fut]
            raw, dt = fut.result()
            txt = raw["choices"][0]["message"].get("content") or ""
            ok = bool(re.search(pat, txt))
            ctok = raw.get("usage", {}).get("completion_tokens", 0)
            results[tid] = {"ok": ok, "text": txt, "tokens": ctok, "dt": dt}
    wall = time.perf_counter() - t0
    return results, wall


def tok_key(item):
    return str(item["token_id"]) if "token_id" in item else item["token"]


def step_kl_and_dlp(ref_item, cur_item):
    cur_map = {tok_key(x): x["logprob"] for x in cur_item["top_logprobs"]}
    ref_map = {tok_key(x): x["logprob"] for x in ref_item["top"]}
    tok0 = ref_item["tok"]
    if tok0 in cur_map:
        dlp = abs(ref_item["lp"] - cur_map[tok0])
    else:
        min_cur = min(cur_map.values()) if cur_map else -20.0
        dlp = abs(ref_item["lp"] - (min_cur - 1.0))

    p_sum = 0.0
    q_min_lp = (min(cur_map.values()) - 1.5) if cur_map else -20.0
    kl = 0.0
    for tok, r_lp in ref_map.items():
        p = math.exp(r_lp)
        p_sum += p
        q_lp = cur_map.get(tok, q_min_lp)
        kl += p * (r_lp - q_lp)
    rem_p = max(0.0, 1.0 - p_sum)
    q_sum = sum(math.exp(v) for v in cur_map.values())
    rem_q = max(1e-7, 1.0 - min(0.999999, q_sum))
    if rem_p > 1e-6:
        kl += rem_p * math.log(max(rem_p, 1e-7) / rem_q)
    return max(0.0, kl), dlp, int(tok_key(cur_item) == tok0)


def capture_tf_states(url):
    all_prompts = list(TF_PROMPTS) + [
        f"Step {k}: Given matrix A of size {32*(k+1)}x{64*(k+1)}, explain optimal CUDA shared-memory tiling and bank-conflict avoidance."
        if k % 3 == 0 else (
            f"Problem {k}: Find the asymptotic expansion of sum_{{j=1}}^n j^{k%4 + 1} / (j + {k+2}) and prove error bounds."
            if k % 3 == 1 else
            f"专题 {k}：分析在 {4*(k%4+1)} 路并发解码下，KV 缓存压缩与推测解码接受率对单步有效带宽利用率的影响。"
        )
        for k in range(24)
    ]
    states = []
    for pid, p in enumerate(all_prompts):
        raw, _ = api_call(url, [{"role": "user", "content": p}], max_tokens=8, thinking=False, logprobs=True, top_logprobs=20)
        lp_list = raw["choices"][0]["logprobs"]["content"]
        steps = [
            {"tok": tok_key(it), "lp": it["logprob"], "top": it["top_logprobs"]}
            for it in lp_list[:8]
        ]
        states.append({"pid": pid, "prompt": p, "steps": steps})
    return states


def eval_tf_states(url, ref_states):
    pf_kl, pf_dlp, pf_top1 = [], [], 0
    dec_kl, dec_dlp, dec_top1, dec_n = [], [], 0, 0
    all_kl, all_dlp, all_top1, all_n = [], [], 0, 0
    for st in ref_states:
        raw, _ = api_call(url, [{"role": "user", "content": st["prompt"]}], max_tokens=8, thinking=False, logprobs=True, top_logprobs=20)
        cur_steps = raw["choices"][0]["logprobs"]["content"]
        ref_steps = st["steps"]
        # Every step t where prefix [0..t-1] matches reference greedy tokens is 100% teacher-forced!
        # Step 0 = prefill output distribution; Steps 1..7 (up to first divergence) = decode output distribution!
        for t in range(min(len(ref_steps), len(cur_steps))):
            kl, dlp, match = step_kl_and_dlp(ref_steps[t], cur_steps[t])
            all_kl.append(kl); all_dlp.append(dlp); all_top1 += match; all_n += 1
            if t == 0:
                pf_kl.append(kl); pf_dlp.append(dlp); pf_top1 += match
            else:
                dec_kl.append(kl); dec_dlp.append(dlp); dec_top1 += match; dec_n += 1
            if not match:
                break

    return {
        "n_positions": all_n,
        "n_prefill_pos": len(pf_kl),
        "n_decode_pos": dec_n,
        "mean_kl_nats": sum(all_kl) / max(1, all_n),
        "prefill_kl_nats": sum(pf_kl) / max(1, len(pf_kl)),
        "decode_kl_nats": sum(dec_kl) / max(1, dec_n),
        "max_kl_nats": max(all_kl) if all_kl else 0.0,
        "top1_agree_pct": 100.0 * all_top1 / max(1, all_n),
        "prefill_top1_pct": 100.0 * pf_top1 / max(1, len(pf_kl)),
        "decode_top1_pct": 100.0 * dec_top1 / max(1, dec_n),
        "mean_abs_dlp": sum(all_dlp) / max(1, all_n),
    }


def eval_niah(url):
    prompt, needles = build_niah_prompt()
    raw, dt = api_call(url, [{"role": "user", "content": prompt}], max_tokens=128, thinking=False)
    txt = raw["choices"][0]["message"].get("content") or ""
    ptok = raw.get("usage", {}).get("prompt_tokens", 0)
    hits = sum(1 for n in needles if n in txt)
    return {"hits": hits, "total": len(needles), "prompt_tokens": ptok, "dt_s": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("mode", choices=["ref", "eval"])
    ap.add_argument("ref_file")
    ap.add_argument("--bg", type=int, default=0, help="Concurrent background streams during 40-task eval")
    ap.add_argument("--skip-niah", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.mode == "ref":
        print("[QEVAL-REF] Capturing 32 teacher-forced logprob distributions...")
        tf = capture_tf_states(args.url)
        print("[QEVAL-REF] Evaluating 40 Math/Code/Logic tasks...")
        tasks, wall = eval_tasks(args.url, bg_streams=0)
        ok = sum(1 for v in tasks.values() if v["ok"])
        niah = {"hits": 0, "total": 4} if args.skip_niah else eval_niah(args.url)
        blob = {"tf_states": tf, "tasks": tasks, "niah": niah}
        with open(args.ref_file, "w") as f:
            json.dump(blob, f)
        print(f"[QEVAL-REF] Saved {args.ref_file} | Tasks: {ok}/40 ({2.5*ok:.1f}%) in {wall:.1f}s | 24K NIAH: {niah['hits']}/{niah['total']} (ptok={niah.get('prompt_tokens',0)}, dt={niah.get('dt_s',0):.2f}s)")
    else:
        ref = json.load(open(args.ref_file))
        stop_bg, bg_threads = start_bg_workers(args.url, args.bg)
        try:
            tf_res = eval_tf_states(args.url, ref["tf_states"])
            tasks, wall = eval_tasks(args.url, bg_streams=args.bg)
        finally:
            stop_bg_workers(stop_bg, bg_threads)
        ok = sum(1 for v in tasks.values() if v["ok"])
        ref_ok = sum(1 for v in ref["tasks"].values() if v["ok"])
        exact_seq = sum(1 for k in tasks if tasks[k]["text"] == ref["tasks"][k]["text"])
        niah = {"hits": -1, "total": 4} if args.skip_niah else eval_niah(args.url)
        summary = {
            "bg_streams": args.bg,
            "task_acc": f"{ok}/40",
            "task_acc_pct": 2.5 * ok,
            "delta_acc_pts": 2.5 * (ok - ref_ok),
            "exact_seq_match": f"{exact_seq}/40",
            "exact_seq_pct": 2.5 * exact_seq,
            "tf_kl_nats": tf_res["mean_kl_nats"],
            "pf_kl_nats": tf_res["prefill_kl_nats"],
            "dec_kl_nats": tf_res["decode_kl_nats"],
            "tf_top1_agree_pct": tf_res["top1_agree_pct"],
            "pf_top1_pct": tf_res["prefill_top1_pct"],
            "dec_top1_pct": tf_res["decode_top1_pct"],
            "n_tf_pos": tf_res["n_positions"],
            "n_dec_pos": tf_res["n_decode_pos"],
            "tf_mean_abs_dlp": tf_res["mean_abs_dlp"],
            "niah": f"{niah['hits']}/{niah['total']}" if niah["hits"] >= 0 else "skipped",
            "niah_dt_s": niah.get("dt_s", 0.0),
            "niah_ptok": niah.get("prompt_tokens", 0),
            "eval_wall_s": wall,
        }
        print(
            f"[QEVAL] Acc={ok}/40 ({2.5*ok:.1f}%, dAcc={summary['delta_acc_pts']:+.1f}pt) | "
            f"SeqMatch={exact_seq}/40 ({2.5*exact_seq:.1f}%) | "
            f"TF_KL={tf_res['mean_kl_nats']:.5f} (PF={tf_res['prefill_kl_nats']:.5f}, DEC={tf_res['decode_kl_nats']:.5f} over {tf_res['n_decode_pos']} pos) | "
            f"Top1={tf_res['top1_agree_pct']:.1f}% (DEC={tf_res['decode_top1_pct']:.1f}%) | "
            f"|dLP|={tf_res['mean_abs_dlp']:.5f} | "
            f"NIAH={summary['niah']}"
        )
        if args.out:
            with open(args.out, "w") as f:
                json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
