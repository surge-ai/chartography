"""Expand directory entries in a judge.toml [judge].files list, in place.

rewardkit only reads the top level of directories listed in ``files``, so agent
deliverables written to subdirectories of /app would be invisible to the judge.
This runs at verification time (when the agent's outputs actually exist) and
replaces each directory entry with an explicit recursive file list.

Usage: python3 expand_judge_files.py <path/to/judge.toml>
"""

import json
import os
import re
import sys
from pathlib import Path

# Dependency/VCS noise only. Other hidden files are kept: a task deliverable
# may legitimately be a dotfile (.env.example, .github/workflows/*, ...).
SKIP_DIRS = {"__pycache__", "node_modules", ".git", ".venv"}
MAX_FILES = 500


def expand(entries: list[str]) -> list[str]:
    expanded: list[str] = []
    for entry in entries:
        p = Path(entry)
        # Drop symlinked entries: an agent-created link (e.g. answer.md pointed
        # at a verifier-only file like judge.toml) would otherwise be read in
        # the verifier context and sent to the judge, exposing trusted data or
        # letting the reference grade against itself. A dropped answer file
        # grades as absent, not as its link target.
        if p.is_symlink():
            continue
        if not p.is_dir():
            expanded.append(entry)
            continue
        root_resolved = p.resolve()
        found: list[str] = []
        for dirpath, dirnames, filenames in os.walk(p):
            # Prune noise directories before descending (rglob would walk the
            # entire node_modules/.git tree only to discard it afterwards).
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                f = Path(dirpath) / name
                # Skip symlinks: an agent-created link (e.g. to
                # /proc/self/environ) would otherwise be read in the verifier
                # context and sent to the judge. Also require the resolved
                # path to stay under the listed root.
                if f.is_symlink() or not f.is_file():
                    continue
                if not f.resolve().is_relative_to(root_resolved):
                    continue
                found.append(str(f))
        expanded.extend(sorted(found))
    return expanded


def main() -> None:
    toml_path = Path(sys.argv[1])
    text = toml_path.read_text()
    # The files list is machine-generated on a single line; a targeted rewrite
    # avoids reserializing the whole TOML (which would mangle the multiline
    # criterion strings).
    match = re.search(r"^files = (\[.*\])$", text, flags=re.M)
    if not match:
        return
    expanded = expand(json.loads(match.group(1)))
    if len(expanded) > MAX_FILES:
        print(
            f"WARNING: {len(expanded)} judge files found; only the first "
            f"{MAX_FILES} (sorted) are sent to the judge. Files beyond the "
            "limit are never evaluated.",
            file=sys.stderr,
        )
    # ensure_ascii=False keeps non-BMP characters (e.g. emoji in filenames)
    # literal; the default \\uXXXX surrogate-pair escapes are invalid TOML.
    toml_path.write_text(
        text[: match.start(1)]
        + json.dumps(expanded[:MAX_FILES], ensure_ascii=False)
        + text[match.end(1) :]
    )
    print(f"judge files expanded to {len(expanded)} file(s)")


if __name__ == "__main__":
    main()
