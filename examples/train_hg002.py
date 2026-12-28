#!/usr/bin/env python3
"""Train the experimental smoke configuration in a fresh output directory."""

from pathlib import Path
from poreflux.training import Config, train

if __name__ == "__main__":
    train(Config.load(Path("configs/smoke_test.yaml")))
