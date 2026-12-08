import json

from bench.backends import MockBackend
from bench.cli import main
from bench.runner import run_benchmark, write_outputs


def test_runner_end_to_end(tmp_path):
    res = run_benchmark(MockBackend(), ["a", "b", "c"], 16, "m", cost_per_1m_tokens=1.0)
    assert res["summary"]["num_requests"] == 3
    jp, mp = write_outputs(res, tmp_path)
    assert json.loads(jp.read_text())["summary"]["total_tokens"] == res["summary"]["total_tokens"]
    assert "Synthetic" in mp.read_text()


def test_cli_smoke(tmp_path, capsys):
    prompts = tmp_path / "p.txt"
    prompts.write_text("one\n\ntwo\nthree\n")
    out = tmp_path / "out"
    code = main(["--backend", "mock", "--prompts", str(prompts), "--max-tokens", "8",
                 "--output-dir", str(out), "--cost-per-1m-tokens", "0.5"])
    assert code == 0
    assert json.loads((out / "results.json").read_text())["summary"]["num_requests"] == 3
    assert (out / "report.md").exists()


def test_cli_missing_engine_exits_nonzero(tmp_path, capsys):
    prompts = tmp_path / "p.txt"
    prompts.write_text("x\n")
    try:
        import sglang  # noqa: F401
        return
    except ImportError:
        pass
    code = main(["--backend", "sglang", "--model", "m", "--prompts", str(prompts)])
    assert code == 2
    assert "not installed" in capsys.readouterr().err
