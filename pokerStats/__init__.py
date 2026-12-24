from os.path import isfile
from os.path import dirname

version_file = "{}/version.txt".format(dirname(__file__))

if isfile(version_file):
    with open(version_file) as version_file:
        __version__ = version_file.read().strip()

_RL_NAMES = {
    "PokerEnv", "Action", "NUM_ACTIONS", "OBS_DIM",
    "PPOAgent", "RolloutBuffer", "PokerNet",
}


def __getattr__(name):
    # Loaded on first use so that the engine, viewer and bots do not import torch.
    if name in _RL_NAMES:
        import pokerStats.rl as rl
        return getattr(rl, name)
    raise AttributeError(f"module 'pokerStats' has no attribute {name!r}")
