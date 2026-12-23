import importlib.util
import unittest

HAS_DEPS = (
    importlib.util.find_spec("gymnasium") is not None
    and importlib.util.find_spec("numpy") is not None
)


@unittest.skipUnless(HAS_DEPS, "gymnasium + numpy required (install optional test dependencies)")
class HybridEnvUnitTest(unittest.TestCase):
    def test_five_masked_random_episodes_zero_refusals_and_softlocks(self) -> None:
        import numpy as np

        from balatro_fsd.env.hybrid_env import HYBRID_OBS_DIM, BalatroHybridEnv

        env = BalatroHybridEnv(seed_prefix="HYBRID_UNIT_", max_steps=1500)
        rng = np.random.default_rng(123)
        try:
            for ep in range(5):
                obs, info = env.reset(seed=ep)
                self.assertEqual(obs.shape, (HYBRID_OBS_DIM,))
                self.assertTrue(np.isfinite(obs).all())
                self.assertFalse(info["refused"])

                done = False
                truncated = False
                steps = 0
                while not done and not truncated:
                    mask = env.action_masks()
                    legal = np.flatnonzero(mask)
                    self.assertGreater(len(legal), 0)
                    action = int(rng.choice(legal))
                    obs, _rew, done, truncated, info = env.step(action)
                    self.assertEqual(obs.shape, (HYBRID_OBS_DIM,))
                    self.assertTrue(np.isfinite(obs).all())
                    self.assertFalse(info["refused"], f"Refused action on step {steps}: {info}")
                    steps += 1

                self.assertFalse(truncated, f"Episode {ep} truncated at max_steps (softlock)")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
