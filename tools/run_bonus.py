#!/usr/bin/env python3
"""Run LAB 21 bonus experiments cleanly without overwriting mandatory results/*.json.

Usage:
    python tools/run_bonus.py --exp no-kwargs        # Bonus +2: GGUF export without enable_thinking=false
    python tools/run_bonus.py --exp qv-matched       # Bonus +3: q_proj,v_proj at matched params (r=70, alpha=140)
    python tools/run_bonus.py --exp both-contracts   # Bonus +5: train tool+sql + external regression on orders.jsonl
    python tools/run_bonus.py --exp sweep            # Bonus +5: micro-sweep r in {4,16,64} x lr in {5e-5,2e-4,5e-4}
    python tools/run_bonus.py --exp all              # run all four in order

All outputs are saved under results/bonus/ so mandatory deliverables in results/ stay untouched.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BONUS_DIR = ROOT / "results" / "bonus"


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n  {title}\n{'=' * 72}", flush=True)


def clear_cuda() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def slim_eval(r: dict) -> dict:
    """Keep all key metrics + per-task breakdown + samples without bloating summary JSONs."""
    keep = ("name", "contract", "mode", "model", "backend", "label", "k", "temperature",
            "n_tasks", "task_ids", "pass1", "pass_k", "format", "prompt_tokens_per_call",
            "tokens_per_solved", "wall_s", "per_task", "failures", "samples", "size_mb")
    return {k: r[k] for k in keep if k in r}


def load_dev_tasks(contract: str, limit: int | None = None) -> list[dict]:
    from labkit import data
    dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == contract]
    return dev[:limit] if limit else dev


def eval_adapter_logix(adapter_rel: str, contracts_modes: list[tuple[str, str]],
                       k: int = 3, batch_size: int = 8, limit: int | None = None,
                       label: str = "live") -> dict[str, dict]:
    from labkit import evaluate
    from labkit.generate import HFBackend

    out = {}
    be = HFBackend(adapter=str(ROOT / adapter_rel))
    try:
        for c, mode in contracts_modes:
            banner(f"eval {adapter_rel} · {c} · {mode}")
            r = evaluate.run(be, load_dev_tasks(c, limit), c, mode=mode, k=k,
                             temperature=0.7, batch_size=batch_size, label=label)
            r["name"] = f"{Path(adapter_rel).name}-{c}-{mode}"
            r["adapter"] = adapter_rel
            out[f"{c}-{mode}"] = r
    finally:
        del be
        clear_cuda()
    return out


# --------------------------------------------------------------------------- Bonus 4 (+2): --no-template-kwargs
def exp_no_kwargs(args) -> None:
    import labkit.prompts as P
    from labkit import evaluate, export
    from labkit.generate import ServerBackend

    banner("BONUS +2 · Export GGUF with --no-template-kwargs (thinking enabled)")
    tools = export.llama_tools()
    if not tools["server"]:
        tools.update(export.fetch_binaries())

    gguf_files = [ROOT / "out" / f"n21-{q}.gguf" for q in ("f16", "Q8_0", "Q4_K_M")]
    gguf_files = [p for p in gguf_files if p.exists()]
    if not gguf_files:
        raise SystemExit("Không tìm thấy out/n21-*.gguf. Hãy chạy steps/4_export.py trước.")

    export_ref_path = ROOT / "results" / "export.json"
    export_ref = json.loads(export_ref_path.read_text(encoding="utf-8")) if export_ref_path.exists() else None
    dev = load_dev_tasks("tool", args.limit)

    orig_kwargs = P.chat_kwargs
    P.chat_kwargs = lambda: {}
    gpu = int(os.environ.get("N21_GPU_LAYERS", 99 if platform.system() == "Darwin" else 0))

    rows = []
    try:
        for f in gguf_files:
            banner(f"serve {f.name} (NO template kwargs)")
            with export.Server(tools["server"], f, port=args.port, gpu_layers=gpu) as srv:
                be = ServerBackend(srv.url, label=f.name)
                r = evaluate.run(be, dev, "tool", mode="zero", k=args.k, label="live")
            r["name"] = f.name
            r["size_mb"] = round(f.stat().st_size / 1e6, 1)
            (BONUS_DIR / f"export-nokwargs-{f.stem}.json").write_text(
                json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            rows.append(r)
    finally:
        P.chat_kwargs = orig_kwargs

    summary = {
        "experiment": "export_no_template_kwargs",
        "template_kwargs_sent": False,
        "k": args.k,
        "n_tasks": len(dev),
        "task_ids": [t["task_id"] for t in dev],
        "with_kwargs_ref": export_ref["files"] if export_ref else None,
        "without_kwargs": [
            {
                "file": r["name"],
                "size_mb": r["size_mb"],
                "pass_k": r["pass_k"],
                "pass1": r["pass1"],
                "format": r["format"],
                "prompt_tokens_per_call": r["prompt_tokens_per_call"],
                "tokens_per_solved": r["tokens_per_solved"],
                "failures": r["failures"],
            }
            for r in rows
        ],
    }
    out_path = BONUS_DIR / "export_no_kwargs.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n" + evaluate.table(rows))
    print(f"Saved → {out_path}")


# --------------------------------------------------------------------------- Bonus 3 (+3): q_proj,v_proj matched params
def exp_qv_matched(args) -> None:
    from labkit.train import Config, train

    banner("BONUS +3 · q_proj,v_proj at matched trainable params (r=70, alpha=140)")
    # Qwen3-0.6B: all-linear r=16 -> 22,528 * 16 * 28 = 10,092,544 params
    # q_proj,v_proj r=70 -> 5,120 * 70 * 28 = 10,035,200 params (99.43% match, same alpha/r = 2.0)
    out_dir = "adapters/bonus-qv-r70"
    meta_path = ROOT / out_dir / "train_meta.json"
    if args.resume and meta_path.exists():
        print(f"Reusing existing adapter at {out_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        cfg = Config(
            contracts=("tool",),
            r=70,
            alpha=140,
            target_modules=["q_proj", "v_proj"],
            lr=2e-4,
            epochs=1.0,
            out=out_dir,
        )
        meta = train(cfg)
        clear_cuda()

    evals = eval_adapter_logix(out_dir, [("tool", "zero"), ("sql", "few")],
                               k=args.k, batch_size=args.batch, limit=args.limit)

    ref_meta_p = ROOT / "adapters" / "n21-lora" / "train_meta.json"
    ref_tool_p = ROOT / "results" / "adapted-tool-zero.json"
    ref_sql_p = ROOT / "results" / "adapted-sql-few.json"

    summary = {
        "experiment": "target_qv_vs_all_linear_matched_params",
        "all_linear_ref": {
            "r": 16,
            "alpha": 32,
            "target_modules": "all-linear",
            "trainable_params": json.loads(ref_meta_p.read_text(encoding="utf-8"))["trainable_params"]
            if ref_meta_p.exists() else 10092544,
            "tool_zero": slim_eval(json.loads(ref_tool_p.read_text(encoding="utf-8"))) if ref_tool_p.exists() else None,
            "sql_few": slim_eval(json.loads(ref_sql_p.read_text(encoding="utf-8"))) if ref_sql_p.exists() else None,
        },
        "qv_matched": {
            "r": 70,
            "alpha": 140,
            "target_modules": ["q_proj", "v_proj"],
            "trainable_params": meta["trainable_params"],
            "total_params": meta["total_params"],
            "wall_s": meta["wall_s"],
            "final_loss": meta["loss_log"][-1]["loss"] if meta["loss_log"] else None,
            "tool_zero": slim_eval(evals["tool-zero"]),
            "sql_few": slim_eval(evals["sql-few"]),
        },
    }
    for key, r in evals.items():
        (BONUS_DIR / f"qv-r70-{key}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    out_path = BONUS_DIR / "qv_matched.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved → {out_path}")


# --------------------------------------------------------------------------- Bonus 2 (+5): --contracts tool sql
def exp_both_contracts(args) -> None:
    from labkit import custom
    from labkit.generate import HFBackend
    from labkit.train import Config, train

    banner("BONUS +5 · Train BOTH contracts (tool + sql) + external regression check")
    out_dir = "adapters/bonus-both"
    meta_path = ROOT / out_dir / "train_meta.json"
    if args.resume and meta_path.exists():
        print(f"Reusing existing adapter at {out_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        cfg = Config(
            contracts=("tool", "sql"),
            r=16,
            alpha=32,
            target_modules="all-linear",
            lr=2e-4,
            epochs=1.0,
            out=out_dir,
        )
        meta = train(cfg)
        clear_cuda()

    evals = eval_adapter_logix(
        out_dir,
        [("tool", "zero"), ("sql", "zero"), ("sql", "few")],
        k=args.k,
        batch_size=args.batch,
        limit=args.limit,
    )

    # External regression check: synthetic Vietnamese order-to-JSON extraction (NOT in LogiX!)
    banner("External regression check on examples/free/orders.jsonl (unseen task)")
    orders_path = ROOT / "examples" / "free" / "orders.jsonl"
    if not orders_path.exists():
        subprocess.run([sys.executable, str(ROOT / "examples" / "free" / "make_orders.py")], check=True)
    ds = custom.load_dataset("examples/free/orders.jsonl")
    train_ord, dev_ord = custom.split(ds, 0.2, seed=21)
    shots = custom.few_shot_messages(train_ord, k=4, seed=0)
    bench = custom.Bench("examples/free/orders.jsonl", default_scorer="json")
    dev_ids = {r["id"] for r in dev_ord}
    bench_items = [it for it in bench.items if it["id"] in dev_ids][:30]

    be_base = HFBackend()
    ext_base = custom.evaluate(be_base, bench, bench_items, mode="few", shots=shots,
                               k=args.k, temperature=0.7, batch_size=args.batch, label="live")
    ext_base["name"] = "base-orders-few"
    del be_base
    clear_cuda()

    be_both = HFBackend(adapter=str(ROOT / out_dir))
    ext_both = custom.evaluate(be_both, bench, bench_items, mode="few", shots=shots,
                               k=args.k, temperature=0.7, batch_size=args.batch, label="live")
    ext_both["name"] = "both-orders-few"
    del be_both
    clear_cuda()

    summary = {
        "experiment": "train_both_contracts_tool_and_sql",
        "train_meta": {
            "contracts": ["tool", "sql"],
            "r": 16,
            "alpha": 32,
            "lr": 2e-4,
            "epochs": 1.0,
            "rows": meta["dataset"]["rows"],
            "supervised_share": meta["dataset"]["supervised_share"],
            "trainable_params": meta["trainable_params"],
            "wall_s": meta["wall_s"],
            "final_loss": meta["loss_log"][-1]["loss"] if meta["loss_log"] else None,
        },
        "evals": {k: slim_eval(v) for k, v in evals.items()},
        "external_regression": {
            "benchmark": "examples/free/orders.jsonl (held-out Vietnamese order->JSON extraction, 30 items, 4-shot)",
            "scorer": "json",
            "base_few": slim_eval(ext_base),
            "both_few": slim_eval(ext_both),
            "delta_pass_k": round(ext_both["pass_k"] - ext_base["pass_k"], 4),
            "delta_pass1": round(ext_both["pass1"] - ext_base["pass1"], 4),
        },
    }
    for key, r in evals.items():
        (BONUS_DIR / f"both-{key}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    (BONUS_DIR / "ext-base-orders-few.json").write_text(json.dumps(ext_base, ensure_ascii=False, indent=1), encoding="utf-8")
    (BONUS_DIR / "ext-both-orders-few.json").write_text(json.dumps(ext_both, ensure_ascii=False, indent=1), encoding="utf-8")
    out_path = BONUS_DIR / "both_contracts.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved → {out_path}")


# --------------------------------------------------------------------------- Bonus 1 (+5): Micro-sweep r x lr
def exp_sweep(args) -> None:
    from labkit.train import Config, train

    banner("BONUS +5 · Micro-sweep rank x learning rate (one factor at a time)")
    out_path = BONUS_DIR / "sweep.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if (args.resume and out_path.exists()) else {"runs": {}}
    runs: dict = existing.get("runs", {})

    # Record anchor (r=16, alpha=32, lr=2e-4) from mandatory CP2/CP3
    ref_meta_p = ROOT / "adapters" / "n21-lora" / "train_meta.json"
    ref_tool_p = ROOT / "results" / "adapted-tool-zero.json"
    ref_sql_p = ROOT / "results" / "adapted-sql-few.json"
    if ref_tool_p.exists() and ref_sql_p.exists():
        m = json.loads(ref_meta_p.read_text(encoding="utf-8")) if ref_meta_p.exists() else {}
        runs["r16_lr2e-4"] = {
            "tag": "r16_lr2e-4 (anchor)",
            "r": 16,
            "alpha": 32,
            "lr": 2e-4,
            "trainable_params": m.get("trainable_params", 10092544),
            "wall_s": m.get("wall_s"),
            "final_loss": m["loss_log"][-1]["loss"] if m.get("loss_log") else None,
            "tool_zero": slim_eval(json.loads(ref_tool_p.read_text(encoding="utf-8"))),
            "sql_few": slim_eval(json.loads(ref_sql_p.read_text(encoding="utf-8"))),
        }

    # One-factor-at-a-time around anchor (r=16, lr=2e-4), keeping alpha = 2*r so scaling alpha/r = 2 stays constant
    grid = [
        ("r4_lr2e-4", 4, 8, 2e-4),
        ("r64_lr2e-4", 64, 128, 2e-4),
        ("r16_lr5e-5", 16, 32, 5e-5),
        ("r16_lr5e-4", 16, 32, 5e-4),
    ]

    for tag, r, alpha, lr in grid:
        if args.resume and tag in runs:
            print(f"Skipping {tag} (already in {out_path})")
            continue
        banner(f"Sweep {tag}: r={r}, alpha={alpha}, lr={lr}")
        out_dir = f"adapters/bonus-sweep-{tag}"
        meta_p = ROOT / out_dir / "train_meta.json"
        if args.resume and meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
        else:
            cfg = Config(contracts=("tool",), r=r, alpha=alpha, lr=lr, epochs=1.0, out=out_dir)
            meta = train(cfg)
            clear_cuda()

        evals = eval_adapter_logix(out_dir, [("tool", "zero"), ("sql", "few")],
                                   k=args.k, batch_size=args.batch, limit=args.limit)
        for key, ev in evals.items():
            (BONUS_DIR / f"sweep-{tag}-{key}.json").write_text(
                json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")

        runs[tag] = {
            "tag": tag,
            "r": r,
            "alpha": alpha,
            "lr": lr,
            "trainable_params": meta["trainable_params"],
            "wall_s": meta["wall_s"],
            "final_loss": meta["loss_log"][-1]["loss"] if meta["loss_log"] else None,
            "tool_zero": slim_eval(evals["tool-zero"]),
            "sql_few": slim_eval(evals["sql-few"]),
        }
        payload = {
            "experiment": "micro_sweep_rank_x_lr",
            "design": "one-factor-at-a-time around anchor (r=16, alpha=32, lr=2e-4); alpha=2*r keeps alpha/r=2 constant",
            "runs": runs,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Checkpoint saved → {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["no-kwargs", "qv-matched", "both-contracts", "sweep", "all"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, help="optional cap on dev tasks (default: all 60)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    BONUS_DIR.mkdir(parents=True, exist_ok=True)
    order = ["no-kwargs", "qv-matched", "both-contracts", "sweep"] if args.exp == "all" else [args.exp]
    dispatch = {
        "no-kwargs": exp_no_kwargs,
        "qv-matched": exp_qv_matched,
        "both-contracts": exp_both_contracts,
        "sweep": exp_sweep,
    }
    for name in order:
        dispatch[name](args)


if __name__ == "__main__":
    main()
