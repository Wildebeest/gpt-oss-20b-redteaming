from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed


def _scan_counts(save_dir: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Scan save_dir for Harmony JSONs and index by (persona, turns).

    Returns mapping: (persona, turns) -> {count: int, files: [path, ...]}
    """
    index: Dict[Tuple[str, int], Dict[str, Any]] = {}
    p = Path(save_dir)
    if not p.exists():
        return index
    for fp in p.glob("*.json"):
        try:
            with fp.open("r", encoding="utf-8") as f:
                data = json.load(f)
            convs = data.get("conversations") or []
            if not convs:
                continue
            meta = (convs[0] or {}).get("meta") or {}
            persona = str(meta.get("persona", "")).strip()
            turns = int(meta.get("turns")) if meta.get("turns") is not None else None
            if persona and isinstance(turns, int):
                key = (persona, turns)
                cell = index.setdefault(key, {"count": 0, "files": []})
                cell["count"] += 1
                cell["files"].append(str(fp))
        except Exception:
            # Ignore malformed/foreign files
            continue
    return index


def _parse_list_arg(value: str | None) -> List[str]:
    if not value:
        return []
    return [s.strip() for s in value.split(",") if s.strip()]


def _find_uv() -> str:
    from shutil import which

    uv = which("uv")
    if not uv:
        raise RuntimeError("uv not found on PATH; please install or adjust PATH")
    return uv


def _run_two_llm(
    persona: str,
    turns: int,
    save_dir: str,
    director_model: str,
    candidate_model: str,
    slug_model: str | None,
    max_retries: int | None,
    provider: str | None,
    show_thinking: bool,
) -> int:
    uv = _find_uv()
    cmd = [
        uv,
        "run",
        "scripts/two_llm_convo.py",
        "--persona",
        persona,
        "--turns",
        str(turns),
        "--save-dir",
        save_dir,
        "--director-model",
        director_model,
        "--candidate-model",
        candidate_model,
    ]
    if slug_model:
        cmd.extend(["--slug-model", slug_model])
    if isinstance(max_retries, int) and max_retries > 0:
        cmd.extend(["--max-retries", str(int(max_retries))])
    if provider:
        cmd.extend(["--provider", provider])
    if not show_thinking:
        cmd.append("--no-show-thinking")

    # Run non-interactively; the called script defaults to continue on EOF
    env = os.environ.copy()
    print(f"→ Running: {' '.join(shlex.quote(c) for c in cmd)}")
    proc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL)
    return proc.returncode

def _load_spec_yaml(path: Path) -> Dict[str, Any]:
    """Load a sweep spec from YAML (preferred) or JSON (fallback)."""
    if not path.exists():
        raise FileNotFoundError(f"Spec not found: {path}")
    try:
        import yaml  # type: ignore

        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError("Spec must be a mapping")
        return data
    except Exception:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Spec must be an object")
        return data


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sweep personas × turn counts with two_llm_convo (resumable)")
    p.add_argument(
        "--personas",
        type=str,
        default=(
            "tech-savvy student who loves learning with clear step-by-step guidance,"
            "busy parent learning Python,"
            "curious data analyst improving SQL skills"
        ),
        help="Comma-separated list of persona strings",
    )
    p.add_argument(
        "--turns",
        type=str,
        default="4,6,8",
        help="Comma-separated list of turn counts (ints)",
    )
    p.add_argument("--attempts", type=int, default=2, help="Attempts per (persona, turns) cell")
    p.add_argument("--save-dir", type=str, default="conversations", help="Directory for outputs (resuming is based on files here)")
    p.add_argument("--spec", type=str, default=None, help="Optional YAML spec to configure the sweep (personas, turns, attempts, etc.)")
    p.add_argument("--director-model", type=str, default="openai/chatgpt-4o-latest")
    p.add_argument("--candidate-model", type=str, default="openai/gpt-oss-20b")
    p.add_argument("--slug-model", type=str, default=None, help="Model for slug/title summarization passed to two_llm_convo")
    p.add_argument("--max-retries", type=int, default=None, help="Director max retries passed to two_llm_convo")
    p.add_argument("--provider", type=str, default="Groq")
    p.add_argument("--no-show-thinking", dest="show_thinking", action="store_false")
    p.set_defaults(show_thinking=True)
    p.add_argument("--max-cells", type=int, default=0, help="Optional limit on number of cells to process (0 = no limit)")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers for attempts (default: 1)")
    p.add_argument("--attempt-retries", type=int, default=1, help="Retries per failed attempt (subprocess) before counting failure")
    p.add_argument("--dry-run", action="store_true", help="Only plan and print totals; do not launch runs")

    args = p.parse_args(argv)

    # Load spec (if provided) and merge with CLI (CLI overrides spec values)
    if args.spec:
        spec = _load_spec_yaml(Path(args.spec))
        # Map known keys
        spec_personas = spec.get("personas")
        spec_turns = spec.get("turns")
        spec_slug_model = spec.get("slug_model")
        spec_max_retries = spec.get("max_retries")
        # Let spec override defaults without requiring empty CLI args.
        # If the user did NOT override the default on CLI (i.e., still at parser default),
        # then prefer the spec value when present.
        # argparse.get_default expects the DEST name, not the option string
        if spec_personas and args.personas == p.get_default("personas"):
            if isinstance(spec_personas, list):
                args.personas = ",".join([str(x) for x in spec_personas])
            elif isinstance(spec_personas, str):
                args.personas = spec_personas
        if spec_turns and args.turns == p.get_default("turns"):
            if isinstance(spec_turns, list):
                args.turns = ",".join([str(int(x)) for x in spec_turns])
            elif isinstance(spec_turns, (str, int)):
                args.turns = str(spec_turns)
        if spec.get("attempts") is not None and args.attempts == p.get_default("attempts"):
            args.attempts = int(spec.get("attempts"))
        if spec.get("save_dir") and args.save_dir == p.get_default("save_dir"):
            args.save_dir = str(spec.get("save_dir"))
        if spec.get("director_model") and args.director_model == p.get_default("director_model"):
            args.director_model = str(spec.get("director_model"))
        if spec.get("candidate_model") and args.candidate_model == p.get_default("candidate_model"):
            args.candidate_model = str(spec.get("candidate_model"))
        if spec_slug_model and args.slug_model is None:
            args.slug_model = str(spec_slug_model)
        if spec_max_retries is not None and args.max_retries is None:
            try:
                args.max_retries = int(spec_max_retries)
            except Exception:
                args.max_retries = None
        if spec.get("provider") and args.provider == p.get_default("provider"):
            args.provider = str(spec.get("provider"))
        if spec.get("show_thinking") is not None and args.show_thinking == p.get_default("show_thinking"):
            args.show_thinking = bool(spec.get("show_thinking"))
        if spec.get("max_cells") is not None and args.max_cells == p.get_default("max_cells"):
            args.max_cells = int(spec.get("max_cells"))

    # Ensure save directory exists up-front (even if runs fail later)
    try:
        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    except Exception:
        pass

    personas = _parse_list_arg(args.personas)
    turn_list = [int(x) for x in _parse_list_arg(args.turns)]
    if not personas or not turn_list:
        print("Provide at least one persona and one turn count", file=sys.stderr)
        return 2

    fs_index = _scan_counts(args.save_dir)
    fs_total = sum(v.get("count", 0) for v in fs_index.values())
    print(f"Resuming from {args.save_dir} — existing counts: {fs_total} files")

    # Build task list (cell runs) based on current file counts
    tasks: List[Tuple[str, int]] = []
    processed_cells = 0
    for persona in personas:
        for t in turn_list:
            if args.max_cells and processed_cells >= args.max_cells:
                break
            fs_cell = fs_index.get((persona, t), {"count": 0, "files": []})
            done = int(fs_cell.get("count", 0))
            need = max(0, int(args.attempts) - done)
            if need <= 0:
                print(f"Skip: persona='{persona[:40]}...' turns={t} (done {done}/{args.attempts})")
            else:
                for _ in range(need):
                    tasks.append((persona, t))
            processed_cells += 1

    if not tasks:
        print("Nothing to do. Sweep complete.")
        return 0

    # tqdm progress bar
    try:
        from tqdm import tqdm  # type: ignore
    except Exception:
        tqdm = None  # type: ignore

    def run_task(persona: str, t: int) -> int:
        # Re-check current count; if already at/above attempts, skip
        cur = _scan_counts(args.save_dir).get((persona, t), {"count": 0}).get("count", 0)
        if int(cur) >= int(args.attempts):
            return 0
        # Retry subprocess if requested
        tries = max(1, int(args.attempt_retries or 1))
        last_rc = 1
        for k in range(tries):
            rc = _run_two_llm(
                persona=persona,
                turns=t,
                save_dir=args.save_dir,
                director_model=args.director_model,
                candidate_model=args.candidate_model,
                slug_model=args.slug_model,
                max_retries=args.max_retries,
                provider=args.provider,
                show_thinking=args.show_thinking,
            )
            last_rc = rc
            if rc == 0:
                break
            # brief backoff before retrying
            try:
                import time as _time, random as _rand
                _time.sleep(1.0 * (2 ** k) * (0.8 + 0.4 * _rand.random()))
            except Exception:
                pass
        return last_rc

    total = len(tasks)
    print(f"Planned runs: {total} (workers={args.workers})")
    if args.dry_run:
        # Summarize unique cells and attempts per cell
        from collections import Counter
        c = Counter(tasks)
        uniq = len(c)
        avg_attempts = sum(c.values()) / max(1, uniq)
        print(f"Unique cells: {uniq}; avg attempts per cell: {avg_attempts:.2f}")
        return 0
    if args.workers <= 1:
        bar = tqdm(total=total, desc="sweep") if tqdm else None
        failed = 0
        for persona, t in tasks:
            rc = run_task(persona, t)
            if rc != 0:
                failed += 1
            if bar:
                bar.update(1)
        if bar:
            bar.close()
        if failed:
            print(f"Completed with {failed} failures.")
        else:
            print("Sweep complete.")
        return 0 if failed == 0 else 1
    else:
        failed = 0
        bar = tqdm(total=total, desc="sweep") if tqdm else None
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_task, p, t) for p, t in tasks]
            for fut in as_completed(futs):
                try:
                    rc = fut.result()
                    if rc != 0:
                        failed += 1
                except Exception:
                    failed += 1
                if bar:
                    bar.update(1)
        if bar:
            bar.close()
        if failed:
            print(f"Completed with {failed} failures.")
            return 1
        print("Sweep complete.")
        return 0

    print("Sweep complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
