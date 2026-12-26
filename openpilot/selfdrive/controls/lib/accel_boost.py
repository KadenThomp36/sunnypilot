import numpy as np
from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = [-0.5, 1.0]  # m/s the plan runs ahead of holding the current speed: no boost at 0.5 behind, full boost at 1 ahead

# Aggressive only: extra accel while the model is content to hold speed on a clear, straight road but the driver set a higher
# one. The model's plan rarely runs 1 m/s ahead there, so this opens earlier than PLAN_GATE. It closes as soon as the plan or
# the model's accel turns to slowing. The cruise law and the lead MPC still cap the result.
CATCH_UP_BIAS = 0.45  # m/s^2
CATCH_UP_PLAN_GATE = [-0.25, 0.25]  # m/s, as PLAN_GATE
CATCH_UP_MODEL_GATE = [-0.2, 0.0]  # m/s^2 of model accel


def get_accel_boost(personality=log.LongitudinalPersonality.standard):
  # extra accel on top of the model's in m/s^2, and the extra fraction of the model's accel when speeding up
  if personality==log.LongitudinalPersonality.relaxed:
    return 0.0, 0.0
  elif personality==log.LongitudinalPersonality.standard:
    return 0.15, 0.1
  elif personality==log.LongitudinalPersonality.aggressive:
    return 0.3, 0.2
  else:
    raise NotImplementedError("Longitudinal personality not supported")


class AccelBoost:
  def __init__(self, dt=DT_MDL):
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)  # smooths 1-3 frame blips in the plan
    self.catch_up_filter = FirstOrderFilter(0.0, 1.0, dt)
    self.bias_filter = FirstOrderFilter(0.0, 1.0, dt)  # the bias drops at once when the plan slows and comes back over ~1 s

  def reset(self):
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0
    self.catch_up_filter.x = 0.0

  def update(self, sm, output_a_target_e2e, curve_offset):
    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
    pos = sm['modelV2'].position
    # m/s the plan's average speed over the next 10 s (distance / time) runs ahead of the current speed
    plan_ahead = pos.x[-1] / pos.t[-1] - max(sm['carState'].vEgo, 1.0) if len(pos.x) else PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)
    gate = np.interp(self.plan_ahead_filter.x, PLAN_GATE, [0.0, 1.0]) if curve_offset == 0.0 else 0.0  # clear road ahead, none while slowing for a curve
    self.bias_filter.x = min(self.bias_filter.x, bias * gate)  # drop at once when a slowdown shows up in the plan
    self.bias_filter.update(bias * gate)  # come back slowly once it clears

    gas_boost = gate * gain * max(output_a_target_e2e, 0.0)  # boost gas only while the road ahead is clear, braking is left to the model

    catch_up = 0.0
    if sm['selfdriveState'].personality == log.LongitudinalPersonality.aggressive and curve_offset == 0.0:
      # the unfiltered plan as well, so a slowdown closes the gate on the frame it shows up
      catch_up = CATCH_UP_BIAS * float(np.interp(min(plan_ahead, self.plan_ahead_filter.x), CATCH_UP_PLAN_GATE, [0.0, 1.0]) *
                                       np.interp(output_a_target_e2e, CATCH_UP_MODEL_GATE, [0.0, 1.0]))
    self.catch_up_filter.x = min(self.catch_up_filter.x, catch_up)
    self.catch_up_filter.update(catch_up)

    return output_a_target_e2e + gas_boost + self.bias_filter.x + self.catch_up_filter.x
