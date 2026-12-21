"""Call Claude through Claude Code's non-interactive mode (`claude -p`).

This uses the Claude subscription you're signed in with, not a paid API key.
Each call runs with no tools, no MCP servers, no settings, and from an empty
directory, so only our system prompt and message reach the model. Output is
constrained to a JSON schema and returned as a dict.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

DEFAULT_MODEL = "claude-opus-5-5"


class UsageLimitError(RuntimeError):
    """Raised when the subscription's usage limit is hit; rerun later to resume."""


def find_claude() -> str:
    """Locate the CLI: $CLAUDE_BIN, then PATH, then the VS Code extension's bundled binary."""
    if os.environ.get("CLAUDE_BIN"):
        return os.environ["CLAUDE_BIN"]
    if shutil.which("claude"):
        return shutil.which("claude")
    bundled = sorted(glob.glob(os.path.expanduser(
        "~/.vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude")))
    if bundled:
        return bundled[-1]
    sys.exit("Could not find the claude CLI. Set CLAUDE_BIN to its path.")


def claude_version(claude: str | None = None) -> str:
    claude = claude or find_claude()
    return subprocess.run([claude, "--version"], capture_output=True, text=True).stdout.strip()


def call_claude(
    prompt: str,
    system_prompt: str,
    schema: dict,
    model: str = DEFAULT_MODEL,
    effort: str = "low",
    timeout_s: int = 900,
    claude: str | None = None,
) -> dict:
    """Run one `claude -p` call and return its schema-validated structured output."""
    claude = claude or find_claude()
    cmd = [
        claude, "-p", prompt,
        "--system-prompt", system_prompt,
        "--model", model,
        "--effort", effort,
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--no-session-persistence",
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
    ]
    # An empty working directory keeps any project CLAUDE.md or memory out of the prompt.
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout_s)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()[:500]}")
    if out.get("is_error") or out.get("structured_output") is None:
        msg = str(out.get("result") or out.get("subtype") or out)[:500]
        if "limit" in msg.lower():
            raise UsageLimitError(msg)
        raise RuntimeError(msg)
    return out["structured_output"]
