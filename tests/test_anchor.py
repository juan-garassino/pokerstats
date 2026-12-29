"""The anchor stops self-play from going in circles."""
import torch

from pokerStats.learn.anchor import follow, pull
from pokerStats.learn.selfplay import Config, Trainer

torch.set_num_threads(1)
WINS = torch.tensor([[0., -1, 1], [1, 0, -1], [-1, 1, 0]])   # rock, paper, scissors


class Hand(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.tensor([logits]))

    def forward(self):
        return torch.log_softmax(self.logits, dim=1)


def loses_to_best_reply(coef: float, steps=4000) -> float:
    """Self-play at rock, paper, scissors; what a perfect opponent wins at the end (0 = unbeatable)."""
    net, slow = Hand([1.5, 0.0, -0.5]), Hand([1.5, 0.0, -0.5])
    opt = torch.optim.SGD(net.parameters(), lr=0.1)
    worst = 0.0
    for step in range(steps):
        logp = net()
        payoff = (WINS @ logp.exp().detach()[0])     # against a copy of itself
        loss = -(logp.exp()[0] * payoff).sum() + coef * pull(logp, slow().detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
        follow(slow, net, 0.99)
        if step >= steps - 500:
            worst = max(worst, float((WINS @ net().exp().detach()[0]).max()))
    return worst


def test_self_play_circles_without_the_anchor_and_settles_with_it():
    assert loses_to_best_reply(0.0) > 0.3
    assert loses_to_best_reply(0.2) < 0.02


def test_the_trainer_uses_the_anchor_and_restores_it():
    cfg = Config(tables=32, steps=8, width=32, blocks=1, minibatch=512, device="cpu", anchor=0.2, anchor_decay=0.9)
    trainer = Trainer(cfg)
    trainer.train(updates=3)
    gap = (trainer.slow.cards_in.weight - trainer.net.cards_in.weight).abs().max()
    assert gap > 0
    again = Trainer(cfg)
    again.net.load_state_dict(trainer.net.state_dict())
    again.restore(trainer.state())
    torch.testing.assert_close(again.slow.cards_in.weight, trainer.slow.cards_in.weight)
