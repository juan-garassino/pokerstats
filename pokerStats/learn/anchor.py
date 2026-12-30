"""
Keeps self-play from going in circles.

Pure self-play chases itself: it learns to beat its latest version, then what beats that, and can end
up where it began, like rock, paper, scissors. The cure is an anchor: a slow running average of the
network's own weights. Every update is pulled gently towards how the anchor would play, and the anchor
follows a little later, so swings die out while steady improvements carry it along. The anchor never
sits at a table: every opponent is still the current network.

The anchor doubles as the network to keep, since it averages out the noise of single updates.
"""

import torch


def pull(logp: torch.Tensor, anchor_logp: torch.Tensor) -> torch.Tensor:
    """Mean KL divergence of the policy from the anchor's (rows: decisions, columns: actions)."""
    return (logp.exp() * (logp.clamp(min=-30) - anchor_logp.clamp(min=-30))).sum(dim=1).mean()


@torch.no_grad()
def follow(anchor: torch.nn.Module, net: torch.nn.Module, decay: float):
    """Move the anchor a little towards the network, in place."""
    for slow, fast in zip(anchor.parameters(), net.parameters()):
        slow.mul_(decay).add_(fast, alpha=1 - decay)
