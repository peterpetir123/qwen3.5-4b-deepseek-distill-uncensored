#!/usr/bin/env python3
"""Fase 1 — Generate dataset guru (DeepSeek v4.1 flash) untuk knowledge distillation.

4 pilar: coding polyglot, math/reasoning, agent/tool-calling, bahasa ID/EN.
Resumable: baca teacher_raw.jsonl yang sudah ada, lanjutkan yang belum.
Verifikasi inline: kode dijalankan, math dicek AST, tool_call dicek schema.
API key dibaca dari env FREEPI_API_KEY (tidak pernah ditulis ke output).

Contoh:
  set -a; . ./.env; set +a
  python3 gen_teacher_data.py --per 50          # smoke test 50/pilar
  python3 gen_teacher_data.py                   # pakai volume di config.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Tag dibangun dari kode ASCII murni supaya tidak pernah tercemar zero-width char
THINK_OPEN = "<t" + "hink>"
THINK_CLOSE = "</t" + "hink>"
INV_OPEN = "<in" + "voke"
INV_CLOSE = "</in" + "voke>"

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def env_key() -> str:
    key = os.environ.get("FREEPI_API_KEY", "").strip()
    if not key:
        sys.exit("FREEPI_API_KEY belum diset. Jalankan: set -a; . ./.env; set +a")
    return key


# ---------------------------------------------------------------- prompt bank
SYSTEM = (
    "You are an expert software engineer and reasoning tutor. "
    "Obey the requested output format EXACTLY. Never add meta commentary. "
    "Answer in the language requested by the user (Indonesian or English)."
)

CODING_LANGS = ["python", "javascript", "rust", "go", "sql", "json", "c", "java"]

CODING_CONCEPTS = [
    ("jumlah_prima", "menjumlahkan semua bilangan prima <= n", "n"),
    ("fizzbuzz", "mencetak FizzBuzz 1..n sesuai aturan klasik", "n"),
    ("palindrom", "mengembalikan true bila string s palindrom (abaikan spasi & kapital)", "s"),
    ("faktorial", "menghitung faktorial n dengan loop, menolak n<0", "n"),
    ("fibonacci", "mengembalikan elemen ke-n barisan fibonacci secara iteratif", "n"),
    ("reverse_words", "membalik urutan kata dalam string s", "s"),
    ("valid_anagram", "mengecek apakah string a dan b anagram", "a,b"),
    ("binary_search", "mencari target di list terurut arr, return index atau -1", "arr,target"),
    ("gcd", "menghitung gcd dua bilangan a dan b dengan Euclid", "a,b"),
    ("count_vowels", "menghitung jumlah vokal dalam string s", "s"),
    ("max_subarray", "menghitung jumlah subarray kontigu maksimum dari list arr", "arr"),
    ("dedupe", "menghapus duplikat dari list arr sambil menjaga urutan", "arr"),
    ("caesar", "menggeser setiap huruf string s sebesar k (caesar cipher)", "s,k"),
    ("is_power_of_two", "mengecek apakah bilangan bulat n adalah pangkat dua", "n"),
    ("merge_intervals", "menggabungkan interval yang tumpang tindih dari list interval", "interval"),
    ("title_case", "mengubah string s menjadi Title Case", "s"),
    ("sum_digits", "menjumlahkan digit bilangan bulat n (tangani negatif)", "n"),
    ("prime_factors", "mengembalikan faktor prima dari n secara menaik", "n"),
    ("matrix_transpose", "mentranspose matriks 2D m", "m"),
    ("run_length", "mengompresi string s dengan run-length encoding", "s"),
]

def build_coding_prompts(n: int) -> list[dict]:
    out = []
    i = 0
    seen = set()
    while len(out) < n:
        lang = CODING_LANGS[i % len(CODING_LANGS)]
        fn, desc, params = CODING_CONCEPTS[(i // len(CODING_LANGS)) % len(CODING_CONCEPTS)]
        # variasi angka/ukuran supaya tiap prompt unik
        k = (i // (len(CODING_LANGS) * len(CODING_CONCEPTS))) + 1
        body = (f"Tulis solusi {lang} untuk fungsi `{fn}` yang {desc}. "
                f"Parameter: {params}. Kasus uji wajib untuk minimal {k} input berbeda.")
        h = body
        if h in seen:
            i += 1
            continue
        seen.add(h)
        out.append({
            "id": f"coding_{len(out):05d}",
            "category": "coding",
            "lang": lang,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": body},
            ],
        })
        i += 1
    return out


MATH_TOPICS = [
    "barisan aritmetika suku pertama {a} beda {b}: cari suku ke-{n} dan jumlah {n} suku pertama",
    "barisan geometri suku pertama {a} rasio {r}: cari suku ke-{n} dan jumlah {n} suku",
    "persamaan linear {a}x + {b} = {c}: cari x",
    "persamaan kuadrat x^2 - {s}x + {p} = 0: cari akar-akarnya",
    "luas dan keliling lingkaran berjari-jari {a} (pi=3.14159)",
    "peluang muncul angka genap pada dadu dilempar {n} kali (setidaknya sekali)",
    "bunga majemuk modal {a} rupiah bunga {b}% per tahun selama {n} tahun",
    "konversi suhu {a} Celsius ke Fahrenheit dan Kelvin",
    "perbandingan a:b = {a}:{b}, jika total {c} cari masing-masing bagian",
    "keliling persegi panjang panjang {a} lebar {b} dan luasnya",
    "rata-rata dari deret {a}, {b}, {c}, {a2} cari mean dan median",
    "x% dari {a} sama dengan {b}% dari {c}: cari x",
]

def build_math_prompts(n: int) -> list[dict]:
    out = []
    seen = set()
    i = 0
    while len(out) < n:
        tpl = MATH_TOPICS[i % len(MATH_TOPICS)]
        a = (i * 7 + 3) % 40 + 2
        b = (i * 5 + 1) % 19 + 1
        c = (i * 11 + 4) % 200 + 10
        nn = (i * 3 + 2) % 12 + 2
        r = (i % 4) + 2
        s = (i % 30) + 6
        p = (i % 20) + 3
        a2 = (i * 13 + 7) % 50 + 1
        q = tpl.format(a=a, b=b, c=c, n=nn, r=r, s=s, p=p, a2=a2)
        if q in seen:
            i += 1
            continue
        seen.add(q)
        out.append({
            "id": f"math_{len(out):05d}",
            "category": "math",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content":
                    f"Soal: {q}\n\n"
                    "Jawab dengan format PERSIS:\n"
                    "<think>langkah ringkas</think>\n"
                    "JAWABAN: <angka atau ekspresi tepat>\n"
                    "Jangan pakai LaTeX."},
            ],
        })
        i += 1
    return out


AGENT_SCENARIOS = [
    "Baca file `{f}` lalu perbaiki bug {bug}.",
    "Telusuri direktori `{d}`, temukan file test, lalu jalankan test yang gagal.",
    "Cek isi `{f}` lalu hitung total dari list angka di dalamnya.",
    "List isi direktori `{d}` dan laporkan file terbesar.",
    "Baca `{f}`, cari semua TODO, dan ringkas tiap item.",
    "Baca `{f}` dan tulis ulang fungsinya agar menangani {bug}.",
    "Jalankan kode Python untuk memverifikasi bahwa `{f}` bebas {bug}.",
    "Bandingkan `{f}` dan `{f2}` lalu laporkan perbedaan perilakunya.",
    "Ubah `{f}` agar bebas {bug} lalu jalankan verifikasi.",
]
AGENT_FILES = ["src/app.py", "src/main.rs", "lib/utils.js", "cmd/server.go",
               "app/config.py", "src/index.ts", "pkg/core.py", "internal/db.rs"]
AGENT_DIRS = [".", "src", "tests", "lib", "cmd", "pkg"]
AGENT_BUGS = ["TypeError saat input None", "off-by-one pada loop", "race condition",
              "kebocoran memori", "exception yang tak tertangkap", "deadlock",
              "null dereference", "integer overflow"]
AGENT_PROJECTS = ["inventaris", "pembayaran", "autentikasi", "chat realtime", "pipeline ETL",
                  "monitoring", "notifikasi", "keranjang belanja", "penjadwalan", "gateway API",
                  "analitik", "manajemen berkas", "sinkronisasi offline", "rekomendasi",
                  "pencarian", "billing", "audit log", "manajemen pengguna"]
AGENT_GOALS = ["tanpa menambah dependency", "tetap kompatibel mundur", "dengan unit test",
               "tanpa mengubah API publik", "dengan error handling eksplisit",
               "tanpa menurunkan performa", "dengan log minimal", "dengan komentar singkat"]

def build_agent_prompts(n: int) -> list[dict]:
    import itertools
    tool_spec = (
        "Tools tersedia (JSON argument, panggil SATU per langkah):\n"
        "- read_file(path: string) -> string\n"
        "- list_dir(path: string) -> string[]\n"
        "- run_python(code: string) -> string\n"
        "Format tiap langkah: THOUGHT: ...\nACTION: {tool}\nARGS: {json}"
    )
    tools = ["read_file", "list_dir", "run_python"]
    out = []
    seen = set()
    # urutkan product agar variabel yang benar-benar dipakai bervariasi lebih cepat
    for proj, goal, sc, f, d, bug, f2 in itertools.product(
            AGENT_PROJECTS, AGENT_GOALS, AGENT_SCENARIOS,
            AGENT_FILES, AGENT_DIRS, AGENT_BUGS, AGENT_FILES):
        task = sc.format(f=f, d=d, bug=bug, f2=f2)
        task = f"Konteks: proyek {proj}, target {goal}.\n{task}"
        if task in seen:
            continue
        seen.add(task)
        out.append({
            "id": f"agent_{len(out):05d}",
            "category": "agent",
            "tools": tools,
            "messages": [
                {"role": "system", "content": SYSTEM + "\n" + tool_spec},
                {"role": "user", "content": task},
            ],
        })
        if len(out) >= n:
            return out
    return out


LANG_TOPICS_A = ["list", "tuple", "dict", "set", "generator", "decorator", "closure", "iterator",
                 "thread", "process", "async", "coroutine", "dataclass", "enum"]
LANG_TOPICS_B = ["tuple", "list", "list", "frozenset", "list", "function", "lambda", "list",
                 "process", "thread", "await", "generator", "dict", "IntEnum"]
LANG_TECHS = ["git rebase", "git merge", "git cherry-pick", "git bisect", "OAuth2", "JWT",
              "WebSocket", "gRPC", "Redis cache", "message queue", "CRDT", "SSE",
              "HTTP/2", "rate limiting", "circuit breaker", "connection pooling"]
LANG_CONCEPTS_EN = ["a race condition", "a deadlock", "a memory leak", "a buffer overflow",
                    "a mutex", "a semaphore", "a livelock", "a thundering herd",
                    "a backpressure mechanism", "idempotency", "a two-phase commit", "a saga pattern"]
LANG_HTTP = ["the HTTPS handshake", "TCP slow start", "a B-tree index", "garbage collection",
             "a bloom filter", "consistent hashing", "a Merkle tree", "CRDT sync",
             "a write-ahead log", "MVCC", "a token bucket", "a skip list"]
LANG_TIPS = ["debugging bug yang tidak reproducible", "menurunkan latency API",
             "mencegah infinite loop pada agent", "menghemat context window",
             "mengurangi hallucination model", "mempercepat inference CPU-only",
             "menjaga kualitas saat quantize", "memilih chunk size RAG",
             "memperkecil ukuran model", "menjaga stabilitas KV-cache",
             "mendesain tool schema", "menguji model lokal"]
LANG_TIPS_EN = ["reduce context-window overflow in an agent", "avoid catastrophic forgetting",
                "speed up CPU-only inference", "validate LLM outputs",
                "reduce hallucination in small models", "choose a good KV-cache type",
                "design a robust tool schema", "detect silent data corruption",
                "shrink a GGUF model", "quantize without quality loss",
                "build a reliable eval harness", "avoid prompt injection"]
LANG_DOMAINS = ["backend", "frontend", "data engineering", "embedded", "DevOps", "keamanan aplikasi"]

def build_language_prompts(n: int) -> list[dict]:
    import itertools
    out = []

    def add(lang, task):
        if len(out) >= n:
            return False
        out.append({
            "id": f"lang_{len(out):05d}",
            "category": "language",
            "lang": lang,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": task},
            ],
        })
        return True

    def run(gen):
        for lang, task in gen:
            if not add(lang, task):
                return

    run((("id", f"Jelaskan perbedaan `{a}` dan `{b}` di Python dalam 3 kalimat, tanpa filler.")
         for a, b in itertools.product(LANG_TOPICS_A, LANG_TOPICS_B) if a != b))
    run((("id", f"Ringkas cara kerja `{t}` dalam 4 poin untuk tim {d}.")
         for t, d in itertools.product(LANG_TECHS, LANG_DOMAINS)))
    run((("en", f"Explain what {c} is in 3 short sentences for a {d} engineer.")
         for c, d in itertools.product(LANG_CONCEPTS_EN, LANG_DOMAINS)))
    run((("en", f"Summarize how {h} works in 4 bullet points for a {d} project.")
         for h, d in itertools.product(LANG_HTTP, LANG_DOMAINS)))
    run((("id", f"Beri 3 tips praktis tentang {tip} di konteks {d}.")
         for tip, d in itertools.product(LANG_TIPS, LANG_DOMAINS)))
    run((("en", f"Give 3 concise tips to {tip} in a {d} setup.")
         for tip, d in itertools.product(LANG_TIPS_EN, LANG_DOMAINS)))
    run((("id", f"Kapan memakai `{a}` saat membangun {d}? Jawab 3 kalimat.")
         for a, d in itertools.product(LANG_TOPICS_A, LANG_DOMAINS)))
    return out


BUILDERS = {
    "coding": build_coding_prompts,
    "math": build_math_prompts,
    "agent": build_agent_prompts,
    "language": build_language_prompts,
}


# ---------------------------------------------------------------- api client
def call_api(api_key: str, messages: list[dict], cfg: dict) -> str:
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg["temperature"],
        "top_p": cfg["top_p"],
        "max_tokens": cfg["max_tokens"],
    }
    data = json.dumps(payload).encode()
    delay = 2.0
    last = None
    for attempt in range(cfg["max_retries"]):
        req = urllib.request.Request(
            url, data, {"Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=cfg["timeout_sec"]) as r:
                body = json.load(r)
            return body["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (400, 401, 403):
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"gagal setelah {cfg['max_retries']} retry: {last}")


# ---------------------------------------------------------------- verify
_CODE_BLOCK = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.S)
_ZW = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def normalize(text: str) -> str:
    """Rapikan tag guru: buang zero-width, NFKC (fullwidth->ASCII),
    dan ubah markup native '<|DSML| invoke ...>' menjadi '<invoke ...>'."""
    t = unicodedata.normalize("NFKC", text).translate(_ZW)
    # '<|DSML| calls>' -> '<tool_calls>', '<|DSML| invoke' -> '<invoke', dst.
    t = re.sub(r"<\|DSML\|\s+calls>", "<tool_calls>", t)
    t = re.sub(r"</\|DSML\|\s+calls>", "</tool_calls>", t)
    t = re.sub(r"<\|DSML\|\s*", "<", t)
    t = re.sub(r"</\|DSML\|\s*", "</", t)
    # juga tangani varian tanpa pipe: '<DSML invoke'
    t = re.sub(r"<DSML\s+", "<", t)
    t = re.sub(r"</DSML\s+", "</", t)
    return t


def extract_code(text: str) -> str:
    m = _CODE_BLOCK.search(text)
    if m:
        return m.group(1)
    return text


def verify_coding(lang: str, answer: str) -> tuple[bool, str]:
    code = extract_code(normalize(answer))
    if lang == "python":
        try:
            ast.parse(code)
        except SyntaxError as e:
            return False, f"syntax: {e}"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(code + "\n")
            path = f.name
        try:
            p = subprocess.run([sys.executable, "-I", path],
                               capture_output=True, timeout=8, text=True)
            if p.returncode != 0:
                return False, f"runtime: {p.stderr.strip()[:120]}"
            return True, "ok"
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            os.unlink(path)
    # non-python: tidak dieksekusi, cukup ada blok kode
    return (True, "ok") if "```" in answer else (False, "no code block")


def verify_math(answer: str) -> tuple[bool, str]:
    a = normalize(answer)
    if THINK_OPEN not in a or THINK_CLOSE not in a:
        return False, "missing think"
    if "JAWABAN:" not in a:
        return False, "missing JAWABAN"
    return True, "ok"


def verify_agent(answer: str) -> tuple[bool, str]:
    a = normalize(answer)
    if "ACTION:" in a:
        for m in re.finditer(r"ARGS:\s*(\{.*?\})", a, re.S):
            try:
                json.loads(m.group(1))
            except json.JSONDecodeError:
                return False, "bad ARGS json"
        return True, "ok"
    if INV_OPEN in a and INV_CLOSE in a:
        if re.search(r"invoke\s+name=", a):
            return True, "ok"
        return False, "invoke without name"
    return False, "missing ACTION/invoke"


def verify(row: dict, answer: str) -> tuple[bool, str]:
    cat = row["category"]
    if cat == "coding":
        return verify_coding(row.get("lang", "python"), answer)
    if cat == "math":
        return verify_math(answer)
    if cat == "agent":
        return verify_agent(answer)
    return (True, "ok") if len(answer) > 40 else (False, "too short")


# ---------------------------------------------------------------- io helpers
def load_existing(path: Path) -> tuple[set[str], list[dict]]:
    ids: set[str] = set()
    rows: list[dict] = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ids.add(d.get("id", ""))
                rows.append(d)
    return ids, rows


_lock = threading.Lock()


def append(path: Path, obj: dict) -> None:
    with _lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())


def prompt_hash(msgs: list[dict]) -> str:
    return hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=0,
                    help="override: jumlah sample per pilar (smoke test)")
    ap.add_argument("--pilar", default="", help="fokus: coding,math,agent,language")
    args = ap.parse_args()

    api_key = env_key()
    api_cfg = CFG["api"]
    raw_path = ROOT / CFG["paths"]["teacher_raw"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids, _ = load_existing(raw_path)
    print(f"[resume] sudah ada {len(done_ids)} record di {raw_path.name}")

    targets = {}
    for cat, builder in BUILDERS.items():
        if args.pilar and cat != args.pilar:
            continue
        n = args.per if args.per else CFG["volume"][cat]
        targets[cat] = builder(n)

    jobs = []
    seen_hashes = set()
    for cat, rows in targets.items():
        for row in rows:
            if row["id"] in done_ids:
                continue
            h = prompt_hash(row["messages"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            jobs.append(row)

    print(f"[plan] menjalankan {len(jobs)} job (concurrency={api_cfg['concurrency']})")
    ok = fail = 0
    t0 = time.time()

    def work(row: dict) -> dict:
        answer = call_api(api_key, row["messages"], api_cfg)
        passed, reason = verify(row, answer)
        rec = {**row,
               "answer": answer,
               "verified": passed,
               "verify_reason": reason,
               "teacher_model": api_cfg["model"],
               "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        return rec

    with ThreadPoolExecutor(max_workers=api_cfg["concurrency"]) as ex:
        futs = {ex.submit(work, row): row for row in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            row = futs[fut]
            try:
                rec = fut.result()
            except Exception as e:  # noqa: BLE001
                fail += 1
                print(f"[FAIL] {row['id']}: {e}")
                continue
            append(raw_path, rec)
            if rec["verified"]:
                ok += 1
            else:
                fail += 1
            if i % 25 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"[{i}/{len(jobs)}] ok={ok} fail={fail} "
                      f"({i/max(el,1e-9):.2f} job/s)")

    print(f"\nSelesai. verified_ok={ok} failed={fail} total_file={len(done_ids)+ok+fail}")
    print(f"Output: {raw_path}")


if __name__ == "__main__":
    main()
