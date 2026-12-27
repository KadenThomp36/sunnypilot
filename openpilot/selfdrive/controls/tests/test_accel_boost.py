import unittest
from types import SimpleNamespace as NS

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost

P = log.LongitudinalPersonality


def sm(personality, plan_ahead, v_ego=20.0, gap=8.0):
  return {'selfdriveState': NS(personality=personality), 'carState': NS(vEgo=v_ego, vCruise=(v_ego + gap) * 3.6),
          'modelV2': NS(position=NS(x=[0.0, (v_ego + plan_ahead) * 10.0], t=[0.0, 10.0]))}


def run(boost, personality, plan_ahead, a_model=0.0, curve_offset=0.0, frames=200, **kwargs):
  for _ in range(frames):
    out = boost.update(sm(personality, plan_ahead, **kwargs), a_model, curve_offset)
  return out


class TestAccelBoost(unittest.TestCase):
  def test_relaxed_and_standard_unchanged(self):
    self.assertAlmostEqual(run(AccelBoost(), P.relaxed, 2.0), 0.0, places=3)
    self.assertAlmostEqual(run(AccelBoost(), P.standard, 2.0), 0.15, places=3)

  def test_aggressive_matches_stock_acc_when_model_holds_speed(self):
    for v_ego, gap, a_stock in ((20.0, 8.0, 0.9), (20.0, 2.5, 0.65), (20.0, 1.35, 0.45), (33.0, 8.0, 0.72), (13.5, 8.0, 0.9)):
      self.assertAlmostEqual(run(AccelBoost(), P.aggressive, 0.5, v_ego=v_ego, gap=gap), a_stock, places=2)

  def test_no_catch_up_at_or_above_set_speed(self):
    for gap in (0.0, -5.0):
      b = AccelBoost()
      run(b, P.aggressive, 0.5, gap=gap)
      self.assertEqual(b.catch_up_filter.x, 0.0)

  def test_no_catch_up_at_low_speed(self):
    # rolling up to a red light behind a turning car: the plan runs ahead and the model asks for ~0, only the model may decide to go
    for v_ego in (0.0, 0.4, 2.0, 5.0, 9.0):
      b = AccelBoost()
      run(b, P.aggressive, 5.0, v_ego=v_ego, gap=18.0)
      self.assertEqual(b.catch_up_filter.x, 0.0)

  def test_catch_up_drops_at_once_when_slowing_into_low_speed(self):
    b = AccelBoost()
    run(b, P.aggressive, 0.5, v_ego=15.0)
    self.assertGreater(b.catch_up_filter.x, 0.5)
    run(b, P.aggressive, 0.5, v_ego=8.9, frames=1)
    self.assertEqual(b.catch_up_filter.x, 0.0)

  def test_model_asking_for_more_is_not_stacked(self):
    b = AccelBoost()
    run(b, P.aggressive, 2.0, a_model=1.2)
    self.assertEqual(b.catch_up_filter.x, 0.0)

  def test_catch_up_drops_on_the_first_slowing_frame(self):
    for plan_ahead, a_model, curve_offset in ((-1.0, 0.0, 0.0), (0.5, -0.2, 0.0), (0.5, 0.0, -0.1)):
      b = AccelBoost()
      run(b, P.aggressive, 0.5)
      self.assertGreater(b.catch_up_filter.x, 0.5)
      run(b, P.aggressive, plan_ahead, a_model, curve_offset, frames=1)
      self.assertEqual(b.catch_up_filter.x, 0.0)

  def test_one_frame_dip_in_the_plan_is_ignored(self):
    b = AccelBoost()
    run(b, P.aggressive, 0.5)
    before = b.catch_up_filter.x
    run(b, P.aggressive, 0.0, frames=1)
    self.assertGreater(b.catch_up_filter.x, 0.9 * before)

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
