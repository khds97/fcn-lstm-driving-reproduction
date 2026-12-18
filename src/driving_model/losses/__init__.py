"""Training objectives."""

from .discrete_action_loss import DiscreteActionLoss
from .privileged_training_loss import PrivilegedTrainingLoss

__all__ = ["DiscreteActionLoss", "PrivilegedTrainingLoss"]
