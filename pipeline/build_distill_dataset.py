#!/usr/bin/env python3
"""Fase 2 — Gabungkan & siapkan dataset distilasi untuk QLoRA student.

Sumber:
1. data/teacher_raw.jsonl  → hanya record verified==True yang dipakai
2. gold dataset            → qwen4b_agent_gold_train/val (di-upsample)
3. (opsional) subset publik → NuminaMath / Magicoder jika use_public_mix=true

Output: data/distill_train.jsonl, data/distill_val.jsonl
Format: {"messages":[...], "tools":[...]} siap apply_chat_template di Colab.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import sanitize_teacher as san

ROOT = Path(__file__).resolve().parent
TOOL_SCHEMAS = json.loads((ROOT / "tool_schemas.json").read_text(encoding="utf-8"))
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
P = CFG["paths"]
D = CFG["dataset"]


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return out


def expand_tools(tools):
    """Ubah ['read_file',...] -> skema JSON penuh agar apply_chat_template valid."""
    if not tools:
        return []
    out = []
    for t in tools:
        if isinstance(t, dict):
            out.append(t)
        elif isinstance(t, str):
            if t in TOOL_SCHEMAS:
                out.append(TOOL_SCHEMAS[t])
    return out


def to_messages(row: dict) -> dict:
    """Bangun messages bersih. Guru: sanitasi jawaban + parse tool_calls."""
    msgs = list(row["messages"])
    answer = row.get("answer")
    if answer:
        clean_text, calls = san.clean_answer(answer)
        if calls:
            asst = {"role": "assistant", "content": clean_text, "tool_calls": calls}
        else:
            asst = {"role": "assistant", "content": clean_text}
        msgs = msgs + [asst]
    return {"messages": msgs, "tools": expand_tools(row.get("tools"))}


def dedupe_key(row: dict) -> str:
    msgs = row["messages"]
    user = next((m["content"] for m in msgs if m["role"] == "user"), "")
    asst = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
    return f"{user}||{asst}"


def main() -> None:
    random.seed(42)

    raw = load_jsonl(ROOT / P["teacher_raw"])
    teacher = [r for r in raw if r.get("verified")]
    contaminated = [r for r in teacher if san.is_contaminated(r.get("answer", ""))]
    teacher = [r for r in teacher if not san.is_contaminated(r.get("answer", ""))]
    print(f"teacher_raw={len(raw)} verified={len(teacher) + len(contaminated)} "
          f"dropped_contaminated={len(contaminated)} kept={len(teacher)}")

    gold_train = load_jsonl(Path(P["gold_train"]))
    gold_val = load_jsonl(Path(P["gold_val"]))
    print(f"gold_train={len(gold_train)} gold_val={len(gold_val)}")

    train_rows: list[dict] = []
    val_rows: list[dict] = []

    # teacher verified → messages
    for r in teacher:
        train_rows.append(to_messages(r))

    # gold upsample
    for _ in range(D["gold_upsample"]):
        for r in gold_train:
            train_rows.append(to_messages(r))

    # validasi dari gold val
    for r in gold_val:
        val_rows.append(to_messages(r))

    # public mix optional (butuh internet + datasets, biasanya di Colab)
    if D.get("use_public_mix"):
        try:
            from datasets import load_dataset  # type: ignore
            math_ds = load_dataset("project-numina/NuminaMath-CoT",
                                   split=f"train[:{D['public_math_samples']}]")
            for it in math_ds:
                train_rows.append({"messages": [
                    {"role": "system", "content": "Solve step by step carefully and concisely."},
                    {"role": "user", "content": it["problem"]},
                    {"role": "assistant", "content": it["solution"]},
                ], "tools": []})
            code_ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K",
                                   split=f"train[:{D['public_code_samples']}]")
            for it in code_ds:
                train_rows.append({"messages": [
                    {"role": "system", "content": "Write clean, verified code in the exact language requested."},
                    {"role": "user", "content": it["instruction"]},
                    {"role": "assistant", "content": it["response"]},
                ], "tools": []})
            print("public mix ditambahkan")
        except Exception as e:  # noqa: BLE001
            print(f"[warn] public mix dilewati: {e}")

    # dedupe
    seen = set()
    deduped = []
    for r in train_rows:
        k = dedupe_key(r)
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)
    train_rows = deduped

    # split val tambahan dari teacher bila gold_val sedikit
    random.shuffle(train_rows)
    n_val = max(1, int(len(train_rows) * D["val_ratio"]))
    extra_val = train_rows[:n_val]
    train_rows = train_rows[n_val:]
    val_rows.extend(extra_val)

    out_train = ROOT / P["distill_train"]
    out_val = ROOT / P["distill_val"]
    for path, rows in [(out_train, train_rows), (out_val, val_rows)]:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"distill_train={len(train_rows)} → {out_train}")
    print(f"distill_val={len(val_rows)} → {out_val}")

    # ringkasan per kategori teacher
    from collections import Counter
    cats = Counter(r.get("category", "?") for r in teacher)
    print("kategori teacher:", dict(cats))


if __name__ == "__main__":
    main()
