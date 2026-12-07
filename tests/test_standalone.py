"""The Predictor imports no other component and opens no foreign database (RULES D1, R2); money is never a float."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src" / "predictor"
FORBIDDEN = {"datafeeder", "newsfeeder", "eventhub", "analysts", "registrar", "labelling", "screener", "desk", "operator",
             "proxy", "infrasetup", "trading", "finn", "finndaemon", "agentic_trading"}
NO_FLOAT = ("records.py", "replay.py", "walkforward.py", "plan.py", "rule_v0.py", "null_random.py", "model.py", "jobs.py",
            "report.py", "clients.py", "api.py")


def _modules(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module


def test_no_forbidden_imports():
    bad = [(f.name, n) for f in SRC.rglob("*.py") for n in _modules(f) if n.split(".")[0] in FORBIDDEN]
    assert not bad, bad


def test_guard_detects_a_planted_import(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("from registrar import config\nimport labelling.model\n")
    assert {n.split(".")[0] for n in _modules(p)} & FORBIDDEN == {"registrar", "labelling"}


def test_no_float_calls_in_money_modules():
    for name in NO_FLOAT:
        f = SRC / name
        if not f.exists():
            continue
        calls = [n for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "float"]
        assert not calls, name


def test_no_write_http_site_in_the_clients():
    """The clients only GET (RULES D3, IF-S31 and IF-S32 are read-only)."""
    text = (SRC / "clients.py").read_text()
    assert "POST" not in text and "PUT" not in text and "DELETE" not in text and "method=" not in text
