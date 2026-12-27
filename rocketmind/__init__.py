"""
RocketMind RL — An educational 2D rocket landing simulator with Gymnasium and Stable-Baselines3.
"""

from rocketmind.config import RocketConfig
from rocketmind.env import RocketLanderEnv
from rocketmind.physics import RocketPhysics, RocketState

__all__ = ["RocketConfig", "RocketLanderEnv", "RocketPhysics", "RocketState"]
__version__ = "1.0.0"
