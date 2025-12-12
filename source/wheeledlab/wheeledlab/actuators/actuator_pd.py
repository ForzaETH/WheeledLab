from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.utils import DelayBuffer
from isaaclab.utils.types import ArticulationActions
from isaaclab.actuators import DelayedPDActuator, ImplicitActuator

if TYPE_CHECKING:
    from .actuator_cfg import DCMotorModCfg, DelayedImplicitActuatorCfg

class DCMotorMod(DelayedPDActuator):
    r"""DC motor actuator with **command delay** and **velocity-dependent effort limits** (piecewise).
    This actuator combines three ideas:
      1) **Ideal PD torque computation** (same base as :class:`IdealPDActuator`):
         \tau = k_p (q_des - q) + k_d (\dot{q}_{des} - \dot{q}) + \tau_{ff}
      2) **Command delay** (from :class:`DelayedPDActuator`):
         position/velocity/effort setpoints are passed through a time-lag buffer
         to emulate communication/processing latency.
      3) **Velocity-dependent saturation** (like :class:`DCMotor`), **plus** a
         **piecewise torque clamp at low speeds** to better match real small DC motors
         that can overheat or behave nonlinearly near stall.
    Why this design
    ----------------
    - Many real drivetrains experience latency (sensing/communication/driver),
      so delayed setpoints produce more realistic closed-loop behavior.
    - DC motors have torque–speed limits; we use the velocity-dependent saturation
      used in :class:`DCMotor` to clip torques as speed increases.
    - Near zero speed, small motors often require **tighter torque limits** than the
      ideal DC curve suggests (thermal/current limits, cogging, static friction).
      This class adds an extra **low-velocity region** where effort is clamped to
      a configurable lower limit.
    Behavior summary
    ----------------
    1) The incoming control action (positions/velocities/efforts) is **delayed** using
       internal circular buffers (see `DelayedPDActuator`).
    2) PD torque is computed from delayed setpoints.
    3) If average joint speed is **below** a configured threshold, we apply a tighter,
       **piecewise clamp**:  `[-2 * low_velocity_effort_limit, +low_velocity_effort_limit]`
       (asymmetric by design; see Notes).
       Otherwise, we use a **DC-like saturation** that tapers effort with velocity.
    Configuration (DCMotorModCfg)
    -----------------------------
    This class expects a config that extends `DelayedPDActuatorCfg` / `DCMotorCfg` with:
    - `low_velocity_threshold : float`
        If mean |joint_vel| across the group is **below** this value, we consider
        the joint to be in the "low-speed region" and apply the piecewise clamp.
        (If not set, defaults to -inf → the branch is never taken.)
    - `low_velocity_effort_limit : float or Tensor`
        Symmetric magnitude used for the low-speed clamp. The class applies
        `[-2*low_velocity_effort_limit, +low_velocity_effort_limit]`. If not set,
        falls back to `effort_limit`.
    - Standard DC parameters (from `DCMotorCfg`):
        `effort_limit`, `velocity_limit`, `saturation_effort`.
    Notes
    -----
    - The **asymmetry** in the low-speed clamp `[-2L, +L]` is intentional and can
      be used to bias motion (e.g., stronger braking than acceleration near stall).
      Adjust to your hardware behavior as needed.
    - `velocity_limit` must be provided; it defines the taper in the DC saturation:
         max_effort(v) = sat_effort * (1 - v / velocity_limit)  clipped to [0, effort_limit]
         min_effort(v) = sat_effort * (-1 - v / velocity_limit) clipped to [-effort_limit, 0]
    - Delay settings are inherited from `DelayedPDActuator`:
      `min_delay`, `max_delay` (integer steps).
    Example
    -------
    >>> cfg = DCMotorModCfg(
    ...     # PD gains
    ...     stiffness=10.0, damping=1.0,
    ...     # limits
    ...     effort_limit=0.8, velocity_limit=50.0, saturation_effort=1.0,
    ...     # delay (in physics steps)
    ...     min_delay=0, max_delay=2,
    ...     # low-speed clamp
    ...     low_velocity_threshold=5.0,
    ...     low_velocity_effort_limit=0.25,
    ... )
    >>> actuator = DCMotorMod(cfg, joint_names, joint_ids, num_envs, device)
    """

    cfg: DCMotorModCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DCMotorModCfg, *args, **kwargs):
        # Inherit delay buffers and PD plumbing from DelayedPDActuator.
        super().__init__(cfg, *args, **kwargs)

        # Saturation limit used in the DC torque–speed envelope.
        # If not provided, default to inf → only effort_limit caps the torque.
        if self.cfg.saturation_effort is not None:
            self._saturation_effort = self.cfg.saturation_effort
        else:
            self._saturation_effort = torch.inf

        # Buffers that track instantaneous joint velocity and a zero-effort tensor
        # with correct shape for broadcasting in clipping ops.
        self._joint_vel = torch.zeros_like(self.computed_effort)
        self._zeros_effort = torch.zeros_like(self.computed_effort)

        # A DC motor model requires a velocity limit to build the taper curve.
        if self.cfg.velocity_limit is None:
            raise ValueError("The velocity limit must be provided for the DC motor actuator model.")

        # Low-speed behavior parameters:
        # If not provided, default to -inf (never triggers low-speed branch).
        self._low_velocity_threshold = (
            self.cfg.low_velocity_threshold if self.cfg.low_velocity_threshold is not None else -torch.inf
        )
        # Low-speed effort clamp (fallback to global effort_limit if not provided).
        self._low_velocity_effort_limit = (
            self.cfg.low_velocity_effort_limit if self.cfg.low_velocity_effort_limit is not None else self.cfg.effort_limit
        )

    # --------------------------------------------------------------------- #
    # Operations
    # --------------------------------------------------------------------- #

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        """Apply delay → compute PD torques → clip torques (low-speed or DC saturation).
        1) Delays are applied to joint setpoints (pos/vel/effort).
        2) PD + feedforward effort is computed.
        3) If average |joint_vel| across the group is below `low_velocity_threshold`
           AND the mean velocity error is positive (trying to accelerate),
           use the **low-speed clamp**; else use **DC saturation** via `_clip_effort`.
        4) Pack final efforts into the control action; clear pos/vel (torque control).
        """
        # (1) Apply the configured command delay to the *desired* signals.
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)

        # (2) PD + feedforward
        error_pos = control_action.joint_positions - joint_pos
        error_vel = control_action.joint_velocities - joint_vel
        self.computed_effort = self.stiffness * error_pos + self.damping * error_vel + control_action.joint_efforts

        # Save current joint velocities for DC taper computation.
        self._joint_vel[:] = joint_vel

        # (3) Piecewise clamp at low speed, otherwise DC taper.
        # Average values across the joint group (shape-safe scalars).
        avg_vel = torch.mean(torch.abs(joint_vel))
        avg_error_vel = torch.mean(error_vel)

        if (avg_vel < self._low_velocity_threshold) & (avg_error_vel > 0):
            # Low-speed region:
            # Asymmetric clamp [-2L, +L] to allow stronger braking/holding when needed.
            L = self._low_velocity_effort_limit
            self.applied_effort = torch.clip(self.computed_effort, min=-2 * L, max=L)
        else:
            # Velocity-dependent taper (standard DC envelope).
            self.applied_effort = self._clip_effort(self.computed_effort)

        # (4) Return torque-only command (positions/velocities not used in torque control)
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action

    # --------------------------------------------------------------------- #
    # Helpers
    # --------------------------------------------------------------------- #

    def _clip_effort(self, effort: torch.Tensor) -> torch.Tensor:
        """Clip torques using a DC motor–like velocity envelope.
        max_effort(v) = sat * (1 - v / v_lim)  → clipped to [0, effort_limit]
        min_effort(v) = sat * (-1 - v / v_lim) → clipped to [-effort_limit*2, 0]
        Note:
            The negative side uses `effort_limit*2` for extra braking authority,
            matching the asymmetric choice used in the low-speed branch.
        """
        # Upper taper (reduces positive torque as velocity increases).
        max_effort = self._saturation_effort * (1.0 - self._joint_vel / self.velocity_limit)
        max_effort = torch.clip(max_effort, min=self._zeros_effort, max=self.effort_limit)

        # Lower taper (reduces magnitude of negative torque as velocity increases).
        # Slightly more permissive on the negative side to allow stronger braking.
        min_effort = self._saturation_effort * (-1.0 - self._joint_vel / self.velocity_limit)
        min_effort = torch.clip(min_effort, min=-self.effort_limit * 2, max=self._zeros_effort)

        return torch.clip(effort, min=min_effort, max=max_effort)



class DelayedImplicitActuator(ImplicitActuator):
    """Ideal Implicit actuator with delayed command application.
    This class extends the :class:`ImplicitActuator` class by adding a delay to the actuator commands. The delay
    is implemented using a circular buffer that stores the actuator commands for a certain number of physics steps.
    The most recent actuation value is pushed to the buffer at every physics step, but the final actuation value
    applied to the simulation is lagged by a certain number of physics steps.
    The amount of time lag is configurable and can be set to a random value between the minimum and maximum time
    lag bounds at every reset. The minimum and maximum time lag values are set in the configuration instance passed
    to the class.
    """

    cfg: DelayedImplicitActuatorCfg
    """The configuration for the actuator model."""

    def __init__(self, cfg: DelayedImplicitActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        # instantiate the delay buffers
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        # all of the envs
        self._ALL_INDICES = torch.arange(self._num_envs, dtype=torch.long, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        # number of environments (since env_ids can be a slice)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        # set a new random delay for environments in env_ids
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        # set delays
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        # reset buffers
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # apply delay based on the delay the model for all the setpoints
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        # compte actuator model
        return super().compute(control_action, joint_pos, joint_vel)