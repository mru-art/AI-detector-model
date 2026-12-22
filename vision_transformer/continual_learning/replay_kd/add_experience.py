"""Update the saved replay_kd model with the new experience(s) (e.g. a new art domain) you appended to
EXPERIENCES in cl_common/config.py - no retraining from scratch."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(ROOT)]

from cl_common.runner import add_experience_cli
from replay_kd.strategy import ReplayKD

if __name__ == "__main__":
    add_experience_cli(ReplayKD(), "replay_kd")
