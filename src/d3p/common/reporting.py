"""Reports: every run leaves a JSON + Markdown record with commit, configuration and environment."""

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .config import config_hash


def git_info(repo):
    def run(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    head = run("rev-parse", "--short=12", "HEAD")
    commit = head.stdout.strip() if head.returncode == 0 else "no-commit"
    status = run("status", "--porcelain", "--", ".", ":(exclude)reports")   # the reports themselves must not make the tree look dirty
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else True
    return {"commit": commit, "dirty": dirty}


def env_info():
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "yaml", "pytest", "rosbags"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except ImportError:
            info[mod] = None
    return info


def write_report(component, results, cfg, repo, out_dir):
    """`results` is a JSON-serialisable dict; returns the paths of the written files."""
    git = git_info(repo)
    now = datetime.now(timezone.utc)
    rec = {
        "component": component,
        "time_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git,
        "config_hash": config_hash(cfg),
        "env": env_info(),
        "results": results,
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{now.strftime('%Y-%m-%d')}_{component}_{git['commit']}{'-dirty' if git['dirty'] else ''}"
    jp, mp = out / f"{stem}.json", out / f"{stem}.md"
    jp.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [f"# {component}", "",
             f"- time (UTC): {rec['time_utc']}",
             f"- commit: {git['commit']}{' (uncommitted changes present)' if git['dirty'] else ''}",
             f"- config hash: {rec['config_hash']}",
             f"- python {rec['env']['python']}, numpy {rec['env']['numpy']}", "", "## Results", ""]
    for k, v in results.items():
        lines.append(f"- **{k}**: {v}")
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jp, mp
