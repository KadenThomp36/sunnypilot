import numpy as np
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

PLAN_GATE = [-0.5, 1.0]  # m/s the plan runs ahead of holding the current speed: no boost at 0.5 behind, full boost at 1 ahead

# Aggressive only: below the set speed on a clear, straight road, accelerate at least as hard as the stock Honda ACC does, even
# if the model is content to hold speed. Medians from 128 drives with stock ACC on a 2022 Civic, by how far below the set speed
# it was; less at highway speed as measured. Off below 20 mph, where there was no data and the car may be rolling up to a red
# light or a stopped car. It closes as soon as the plan or the model's accel turns to slowing. The cruise law and the lead MPC
# still cap the result.
CATCH_UP_GAP_BP = [0.0, 0.45, 1.35, 2.5, 4.5]  # m/s below the set speed
CATCH_UP_ACCEL_V = [0.0, 0.1, 0.45, 0.65, 0.9]  # m/s^2
CATCH_UP_SPEED_BP = [9.0, 13.5, 22.0, 33.0]  # m/s
CATCH_UP_SPEED_V = [0.0, 1.0, 1.0, 0.8]
CATCH_UP_PLAN_GATE = [-0.25, 0.25]  # m/s, as PLAN_GATE
CATCH_UP_PLAN_NOISE = 0.5  # m/s the unfiltered plan may dip below the filtered one, single frames often do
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

    output_a_target = output_a_target_e2e + gas_boost + self.bias_filter.x

    catch_up = 0.0
    if sm['selfdriveState'].personality == log.LongitudinalPersonality.aggressive and curve_offset == 0.0:
      v_ego = sm['carState'].vEgo
      a_stock = np.interp(sm['carState'].vCruise * CV.KPH_TO_MS - v_ego, CATCH_UP_GAP_BP, CATCH_UP_ACCEL_V) * \
                np.interp(v_ego, CATCH_UP_SPEED_BP, CATCH_UP_SPEED_V)
      # the unfiltered plan as well, so a real slowdown closes the gate on the frame it shows up
      catch_up = float(max(a_stock - output_a_target, 0.0) *
                       np.interp(min(plan_ahead + CATCH_UP_PLAN_NOISE, self.plan_ahead_filter.x), CATCH_UP_PLAN_GATE, [0.0, 1.0]) *
                       np.interp(output_a_target_e2e, CATCH_UP_MODEL_GATE, [0.0, 1.0]))
    self.catch_up_filter.x = min(self.catch_up_filter.x, catch_up)
    self.catch_up_filter.update(catch_up)

    return output_a_target + self.catch_up_filter.x
