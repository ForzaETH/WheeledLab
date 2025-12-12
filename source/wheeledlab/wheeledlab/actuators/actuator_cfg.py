from dataclasses import MISSING
from isaaclab.utils import configclass
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg

from . import actuator_pd

@configclass
class DCMotorModCfg(DelayedPDActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = actuator_pd.DCMotorMod

    saturation_effort: float = MISSING
    """Peak motor force/torque of the electric DC motor (in N-m)."""

    low_velocity_threshold: float = MISSING
    """Low velocity threshold for the motor model."""

    low_velocity_effort_limit: float = MISSING
    """Effort limit for the low velocity regime of the motor model."""

@configclass
class DelayedImplicitActuatorCfg(ImplicitActuatorCfg):
    """Configuration for a delayed PD actuator."""

    class_type: type = actuator_pd.DelayedImplicitActuator

    min_delay: int = 0
    """Minimum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""

    max_delay: int = 0
    """Maximum number of physics time-steps with which the actuator command may be delayed. Defaults to 0."""