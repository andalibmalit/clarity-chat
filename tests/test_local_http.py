"""Every server Clarity calls is its own, on 127.0.0.1, so no httpx call in `src/` may read
proxy settings or a CA bundle from the environment."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
HTTPX_CALLS = {
    *("get", "post", "put", "patch", "delete", "head", "options", "request", "stream"),
    *("Client", "AsyncClient"),
}


def unguarded_httpx_calls(path: Path) -> list[str]:
    """A file's httpx calls that don't pass trust_env=False (a proxy variable would route a
    local call through the proxy) and verify=False (httpx would load a CA bundle that plain
    HTTP never uses), and its imports that would hide a call from this check: `from httpx
    import ...` and `import httpx as ...`."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "httpx":
            found.append(f"{path.name}:{node.lineno}")
        if isinstance(node, ast.Import) and any(
            a.name == "httpx" and a.asname not in (None, "httpx") for a in node.names
        ):
            found.append(f"{path.name}:{node.lineno}")
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr in HTTPX_CALLS):
            continue
        if not (isinstance(func.value, ast.Name) and func.value.id == "httpx"):
            continue
        off = {
            k.arg
            for k in node.keywords
            if isinstance(k.value, ast.Constant) and k.value.value is False
        }
        if not {"trust_env", "verify"} <= off:
            found.append(f"{path.name}:{node.lineno}")
    return found


def test_every_httpx_call_skips_proxies_and_ca_bundles():
    files = sorted(SRC.rglob("*.py"))
    assert sum("httpx." in f.read_text(encoding="utf-8") for f in files) >= 3
    assert [call for f in files for call in unguarded_httpx_calls(f)] == []


def test_an_httpx_call_that_trusts_the_environment_is_found(tmp_path):
    path = tmp_path / "planted.py"
    path.write_text(
        "import httpx\n"
        "httpx.get(url, trust_env=False, verify=False)\n"
        "httpx.post(url, verify=False)\n"
        "with httpx.stream('POST', url, trust_env=True, verify=False) as r:\n"
        "    pass\n",
        encoding="utf-8",
    )
    assert unguarded_httpx_calls(path) == ["planted.py:3", "planted.py:4"]


def test_each_form_that_could_hide_an_httpx_call_is_found(tmp_path):
    path = tmp_path / "planted.py"
    path.write_text(
        "import httpx\n"
        "httpx.head(url)\n"
        "httpx.options(url, trust_env=False)\n"
        "httpx.AsyncClient(verify=False)\n"
        "from httpx import get\n"
        "import httpx as h\n"
        "import httpx as httpx\n"
        "httpx.AsyncClient(trust_env=False, verify=False)\n",
        encoding="utf-8",
    )
    found = unguarded_httpx_calls(path)
    assert sorted(found, key=lambda s: int(s.split(":")[1])) == [
        f"planted.py:{n}" for n in (2, 3, 4, 5, 6)
    ]
