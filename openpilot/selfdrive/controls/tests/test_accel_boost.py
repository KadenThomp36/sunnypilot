import unittest
from types import SimpleNamespace as NS

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost, CATCH_UP_BIAS

P = log.LongitudinalPersonality


def sm(personality, plan_ahead, v_ego=20.0):
  return {'selfdriveState': NS(personality=personality), 'carState': NS(vEgo=v_ego),
          'modelV2': NS(position=NS(x=[0.0, (v_ego + plan_ahead) * 10.0], t=[0.0, 10.0]))}


def run(boost, personality, plan_ahead, a_model=0.0, curve_offset=0.0, frames=200):
  for _ in range(frames):
    out = boost.update(sm(personality, plan_ahead), a_model, curve_offset)
  return out


class TestAccelBoost(unittest.TestCase):
  def test_relaxed_and_standard_unchanged(self):
    self.assertAlmostEqual(run(AccelBoost(), P.relaxed, 2.0), 0.0, places=3)
    self.assertAlmostEqual(run(AccelBoost(), P.standard, 2.0), 0.15, places=3)

  def test_aggressive_catches_up_when_model_holds_speed(self):
    self.assertGreater(run(AccelBoost(), P.aggressive, 0.25), CATCH_UP_BIAS + 0.1)

  def test_catch_up_drops_on_the_first_slowing_frame(self):
    for plan_ahead, a_model, curve_offset in ((-1.0, 0.0, 0.0), (0.5, -0.2, 0.0), (0.5, 0.0, -0.1)):
      b = AccelBoost()
      run(b, P.aggressive, 0.5)
      self.assertGreater(b.catch_up_filter.x, 0.4)
      run(b, P.aggressive, plan_ahead, a_model, curve_offset, frames=1)
      self.assertEqual(b.catch_up_filter.x, 0.0)

  def test_never_softens_model_braking(self):
    # plan already slowing: exactly the model's own braking
    self.assertAlmostEqual(run(AccelBoost(), P.aggressive, -2.0, a_model=-1.5), -1.5, places=5)

  def test_builds_smoothly_and_resets(self):
    b, prev = AccelBoost(), 0.0
    for _ in range(100):
      out = run(b, P.aggressive, 0.5, frames=1)
      self.assertLess(out - prev, 0.06)
      prev = out
    b.reset()
    self.assertEqual(b.catch_up_filter.x, 0.0)


if __name__ == "__main__":
  unittest.main()
