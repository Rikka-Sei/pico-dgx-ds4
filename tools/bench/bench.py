#!/usr/bin/env python3
"""The bench behind the README numbers. Streams an OpenAI-compatible /v1/chat/completions.

  bench.py URL c1 [RUNS]        one user: RUNS chat + RUNS code requests (default 9), medians
  bench.py URL distinct N       N users at once, a different coding prompt each (N <= 64)
  bench.py URL copies N         N users at once, 3 prompts repeated

512 output tokens per request, temperature 0, thinking off. Each prompt gets a random prefix so
the prefix cache cannot help. The API key is read from $DSGB10_KEY, or from the file named by
$DSGB10_KEY_FILE. Run it with no other traffic on the endpoint. Chat medians of one build
swing by about +-3 tok/s between runs, so compare builds with many runs.
"""
import json, os, random, statistics, sys, threading, time, urllib.request

URL, MODE = sys.argv[1], sys.argv[2]
ARG = int(sys.argv[3]) if len(sys.argv) > 3 else 9
MODEL = os.environ.get("DSGB10_MODEL", "deepseek-v4.1-flash")
KEY = os.environ.get("DSGB10_KEY") or (
    open(os.path.expanduser(os.environ["DSGB10_KEY_FILE"])).read().strip() if os.environ.get("DSGB10_KEY_FILE") else "")

CHAT = ["Explain how a refrigerator works, in plain language, with a few paragraphs.",
        "Write a short story about a lighthouse keeper who finds a message in a bottle.",
        "Compare the Roman and Han empires: government, economy, military, legacy."]
CODE = ["Write a Python LRU cache class with get/put, type hints, docstrings and unit tests.",
        "Write a Rust function that parses a CSV line with quoted fields, plus tests.",
        "Implement Dijkstra's algorithm in TypeScript with a binary heap, with comments.",
        "Write a Go HTTP server with graceful shutdown, a /health route and middleware for request logging.",
        "Implement a thread-safe bounded blocking queue in Java with put/take and timeouts.",
        "Write a C function that reverses a singly linked list in place, plus a small test harness.",
        "Write a SQL schema for a library system (books, members, loans) with indexes and three example queries.",
        "Implement a trie in C++ with insert, search, prefix count and delete.",
        "Write a bash script that rotates log files older than 7 days and compresses them with gzip.",
        "Write a React component in TSX for a paginated, sortable table with a search box.",
        "Implement the A* pathfinding algorithm in Python on a 2D grid with obstacles.",
        "Write a Kotlin data class and repository for a todo app using coroutines and Flow.",
        "Implement a token-bucket rate limiter in Rust that is safe across threads.",
        "Write a Python asyncio web scraper that fetches 50 URLs with a concurrency limit of 5 and retries.",
        "Implement a Swift struct for a matrix with addition, multiplication and transpose, plus tests.",
        "Write a Haskell function for run-length encoding and decoding of strings with QuickCheck properties.",
        "Implement a B+ tree index in C++20 supporting point lookup, range scan, and node splits with tests.",
        "Write a Rust lock-free SPSC ring buffer using atomic acquire/release ordering and benchmark harness.",
        "Implement a Raft leader election state machine in Go with deterministic simulated timers and tests.",
        "Write a Python recursive-descent parser and bytecode evaluator for arithmetic and boolean expressions.",
        "Implement an epoll-based non-blocking TCP echo server in C with per-connection write buffers.",
        "Write a TypeScript Myers diff algorithm for line-by-line text comparison with unified diff formatting.",
        "Implement a red-black tree in Java with insertion, deletion, black-height invariant checks, and tests.",
        "Write a CUDA kernel and host wrapper in C++ for tiled SGEMM with shared-memory bank-conflict avoidance.",
        "Implement a Bloom filter and counting Bloom filter in Rust with configurable false-positive rate.",
        "Write a Go worker pool with context cancellation, exponential backoff retries, and Prometheus metrics.",
        "Implement Tarjan's strongly connected components algorithm in Python with iterative DFS and tests.",
        "Write a C++17 arena memory allocator with alignment support, slab chaining, and unit tests.",
        "Implement a WebSocket frame encoder and decoder in Rust compliant with RFC 6455 masking rules.",
        "Write a PostgreSQL query set using window functions, recursive CTEs, and LATERAL joins for cohort retention.",
        "Implement a skip list in C with probabilistic levels, search, insert, delete, and memory leak checks.",
        "Write a Python Kalman filter for 2D position-velocity tracking with NumPy and synthetic trajectory tests.",
        "Implement an HTTP/1.1 chunked transfer-encoding parser as a zero-copy state machine in Rust.",
        "Write a Scala immutable persistent finger tree supporting O(1) deque operations and concatenation.",
        "Implement Dinic's maximum flow algorithm in C++ with level graph BFS, blocking flow DFS, and tests.",
        "Write a Go consistent hashing ring with virtual nodes, bounded load, and rebalance simulation.",
        "Implement a LZ77 sliding-window compressor and decompressor in Python with round-trip property tests.",
        "Write a TypeScript reactive signals runtime with automatic dependency tracking and batched updates.",
        "Implement a write-ahead log (WAL) in Rust with CRC32C frame checksums, segment rotation, and crash recovery.",
        "Write a C# async channel multiplexer supporting fan-in, fan-out, backpressure, and cancellation tokens.",
        "Implement the Knuth-Morris-Pratt and Boyer-Moore string search algorithms in Java with benchmarks.",
        "Write a Python symbolic differentiator for algebraic and trigonometric ASTs with simplification rules.",
        "Implement a buddy memory allocator in C managing a fixed power-of-two buffer with split and coalesce.",
        "Write a Rust DNS packet parser and builder for A, AAAA, CNAME, and MX records with pointer compression.",
        "Implement an AVL tree in Kotlin with rotations, order-statistic rank/select queries, and tests.",
        "Write a Go gRPC-style binary frame router with length-prefixed multiplexing, deadlines, and flow control.",
        "Implement a Suffix Array with Kasai's LCP array in C++ in O(n log n) time and substring search.",
        "Write a Python SAT solver using DPLL with unit propagation and watched literals on CNF formulas.",
        "Implement a cron expression parser and next-fire timestamp calculator in TypeScript with leap-year tests.",
        "Write a Rust Huffman coding compressor with canonical code tables, bitstream writer, and round-trip tests.",
        "Implement a concurrent skiplist map in Java using CAS operations without global locks, plus stress tests.",
        "Write a C++20 coroutine task and thread-pool scheduler supporting co_await and exception propagation.",
        "Implement a tiny relational query execution engine in Python (scan, filter, hash join, group-by).",
        "Write a Go TAR archive reader and writer supporting PAX extended headers and streaming io.Reader/Writer.",
        "Implement Edmonds' blossom algorithm or Hopcroft-Karp bipartite matching in C++ with verification tests.",
        "Write a Rust JSON tokenizer and streaming SAX parser with line/column error reporting and zero allocations.",
        "Implement a radix tree (patricia trie) IPv4/IPv6 CIDR longest-prefix-match routing table in C.",
        "Write a Python Monte Carlo Tree Search (MCTS) engine with UCB1 selection for Connect Four.",
        "Implement a transactional key-value store in Go with MVCC snapshot isolation and conflict detection.",
        "Write a Zig comptime-genericring queue and fixed-point math library with overflow unit tests.",
        "Implement the Wagner-Fischer edit distance and Hirschberg linear-space alignment algorithm in Rust.",
        "Write a C++ SIMD-friendly sparse matrix CSR SpMV kernel with OpenMP parallelization and reference check.",
        "Implement an OAuth 2.0 PKCE + JWT RS256/HS256 verification middleware in TypeScript using WebCrypto.",
        "Write a Python discrete-event network packet queue simulator (FIFO, WFQ, RED) reporting latency percentiles."]


def req(prompt, max_tokens=512):
    body = {"model": MODEL, "messages": [{"role": "user", "content": f"[{random.random():.8f}] " + prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"thinking": False}}
    head = {"Content-Type": "application/json"}
    if KEY:
        head["Authorization"] = "Bearer " + KEY
    r = urllib.request.Request(URL, json.dumps(body).encode(), head)
    t0 = time.time(); first = None; n = 0; usage = None
    with urllib.request.urlopen(r, timeout=900) as resp:
        for line in resp:
            line = line.strip()
            if not line.startswith(b"data:") or line.endswith(b"[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices", []):
                if c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content"):
                    first = first or time.time(); n += 1
    t1 = time.time()
    toks = (usage or {}).get("completion_tokens", n)
    return toks, (toks - 1) / max(1e-6, t1 - (first or t0))


req("hi", 8)  # warm
if MODE == "c1":
    for kind, P in (("chat", CHAT), ("code", CODE[:3])):
        v = [round(req(P[i % 3])[1], 1) for i in range(ARG)]
        print(f"{kind} 1 user: median {statistics.median(v):.1f} tok/s  {v}", flush=True)
else:
    P = CODE if MODE == "distinct" else CODE[:3]
    res = [0] * ARG
    def w(i): res[i] = req(P[i % len(P)])[0]
    th = [threading.Thread(target=w, args=(i,)) for i in range(ARG)]
    t0 = time.time(); [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - t0
    print(f"{MODE} {ARG} users: {sum(res) / wall:.1f} tok/s total  ({sum(res)} tokens in {wall:.1f} s)", flush=True)
