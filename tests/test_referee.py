"""The referee stops a run only when it is clearly and repeatedly losing."""
import subprocess
import sys
from pathlib import Path

import torch

from pokerStats.learn.net import PokerNet, save

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from referee import judge  # noqa: E402


def test_it_takes_two_clear_losses_to_stop():
    assert not judge([(-30, 2)], -10)
    assert not judge([(-30, 2), (-11, 3)], -10)       # the second could be bad luck
    assert not judge([(-30, 2), (5, 2)], -10)
    assert judge([(5, 2), (-30, 2), (-20, 2)], -10)


def test_it_scores_a_finished_run_and_keeps_the_best(tmp_path):
    torch.manual_seed(0)
    run, reference = tmp_path / "run.pt", tmp_path / "ref.pt"
    save(PokerNet(32, 1), str(run), hands=1)
    save(PokerNet(32, 1), str(reference))
    done = subprocess.Popen([sys.executable, "-c", ""])
    done.wait()
    root = Path(__file__).parent.parent
    out = subprocess.run([sys.executable, "scripts/referee.py", "--run", str(run), "--reference", str(reference),
                          "--pid", str(done.pid), "--tables", "8"], cwd=root, capture_output=True, text=True,
                         env={"PYTHONPATH": str(root), "PATH": "/usr/bin:/bin"})
    assert "average" in out.stdout, out.stderr
    assert (tmp_path / "run_best.pt").exists()


def test_the_running_average_moves_towards_the_latest_network():
    from average import blend
    average, latest = PokerNet(32, 1), PokerNet(32, 1)
    before = average.cards_in.weight.clone()
    blend(average, latest, 0.75)
    torch.testing.assert_close(average.cards_in.weight, 0.75 * before + 0.25 * latest.cards_in.weight)
