import os
import sys
import tempfile
import unittest
import warnings

import gymnasium as gym
import numpy as np
import torch
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
from gymnasium.vector import SyncVectorEnv

# Ensure key_to_door root is importable regardless of test runner invocation
KEY_TO_DOOR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if KEY_TO_DOOR_ROOT not in sys.path:
    sys.path.insert(0, KEY_TO_DOOR_ROOT)

import envs  # noqa: E402, F401
from ad_dark_key2door import ADTransformer, evaluate_in_context, split_info_debug  # noqa: E402
from algorithms.optimal_agent import OptimalAgent, OptimalAgentK2D  # noqa: E402
from calc_target_return import calculate_eps_reward  # noqa: E402
from generate_trajectories import dump_trajectories, generate_data  # noqa: E402
from utils.data import SequenceDataset, load_learning_histories  # noqa: E402


class TestGymnasiumModernization(unittest.TestCase):
    def test_env_checker_zero_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for env_id in ("DarkKey2Door-v0", "DarkKey2DoorSmall-v0", "DarkRoom-v0"):
                env = gym.make(env_id)
                check_env(env.unwrapped)
                env.close()

        self.assertEqual(
            caught,
            [],
            f"Unexpected warnings from check_env: {[str(w.message) for w in caught]}",
        )

    def test_order_enforcing_and_episode_reset_boundary(self):
        env = gym.make("DarkKey2Door-v0", goal_pos=[[0, 1], [0, 2]])
        with self.assertRaises(ResetNeeded):
            env.step(0)

        state, _ = env.reset(seed=0)
        actor = OptimalAgentK2D()
        total_reward = 0.0
        steps = 0
        done = False
        while not done:
            action = actor.act(env.unwrapped.state_to_pos(state), env)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(total_reward, 2.0)
        self.assertLessEqual(steps, env.unwrapped.max_steps)

        # Next episode must cleanly reset has_key back to False
        env.reset(seed=1)
        self.assertFalse(env.unwrapped.has_key)
        env.close()

    def test_optimal_agent_darkroom_unwrapped(self):
        env = gym.make("DarkRoom-v0", goal_pos=[0, 0])
        state, _ = env.reset(seed=0)
        actor = OptimalAgent()
        total_reward = 0.0
        for _ in range(20):
            action = actor.act(env.unwrapped.state_to_pos(state), env)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
        self.assertGreater(total_reward, 0.0)
        env.close()

    def test_sync_vector_env_same_step_matches_single_env_reset(self):
        goals = [[[0, 0], [0, 1]], [[8, 8], [8, 7]]]
        seed = 7
        num_steps = 50

        vec_env = SyncVectorEnv(
            [lambda goal=g: gym.make("DarkKey2Door-v0", goal_pos=goal) for g in goals],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
        single_envs = [gym.make("DarkKey2Door-v0", goal_pos=g) for g in goals]

        vec_obs, _ = vec_env.reset(seed=seed)
        single_obs = [e.reset(seed=seed + i)[0] for i, e in enumerate(single_envs)]
        np.testing.assert_array_equal(vec_obs, np.array(single_obs))

        actor = OptimalAgentK2D()
        saw_done = [False, False]

        for _ in range(num_steps):
            actions = np.array(
                [
                    actor.act(e.unwrapped.state_to_pos(s), e)
                    for e, s in zip(single_envs, single_obs)
                ],
                dtype=np.int64,
            )
            vec_obs, vec_rew, vec_term, vec_trunc, vec_infos = vec_env.step(actions)

            for i, e in enumerate(single_envs):
                s_next, r, term, trunc, _ = e.step(int(actions[i]))
                self.assertEqual(vec_rew[i], r)
                self.assertEqual(bool(vec_term[i]), term)
                self.assertEqual(bool(vec_trunc[i]), trunc)
                if term or trunc:
                    saw_done[i] = True
                    # SAME_STEP must expose the terminal obs in final_obs and reset immediately
                    self.assertIn("final_obs", vec_infos)
                    self.assertEqual(int(vec_infos["final_obs"][i]), s_next)
                    s_next, _ = e.reset()
                single_obs[i] = s_next

            np.testing.assert_array_equal(vec_obs, np.array(single_obs))

        self.assertTrue(all(saw_done), "Expected episodes to terminate during rollout")
        vec_env.close()
        for e in single_envs:
            e.close()

    def test_sync_vector_env_next_step_differs_on_termination(self):
        # Regression check confirming why NEXT_STEP (Gymnasium 1.x default) breaks same-step semantics
        goals = [[[0, 0], [0, 1]]]
        vec_same = SyncVectorEnv(
            [lambda goal=g: gym.make("DarkKey2Door-v0", goal_pos=goal) for g in goals],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
        vec_next = SyncVectorEnv(
            [lambda goal=g: gym.make("DarkKey2Door-v0", goal_pos=goal) for g in goals],
            autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
        )
        actor = OptimalAgentK2D()
        s_same, _ = vec_same.reset(seed=123)
        s_next, _ = vec_next.reset(seed=123)
        self.assertEqual(int(s_same[0]), int(s_next[0]))

        for _ in range(40):
            act = np.array(
                [actor.act(vec_same.envs[0].unwrapped.state_to_pos(int(s_same[0])), vec_same.envs[0])]
            )
            s_same, r_same, term_same, trunc_same, _ = vec_same.step(act)
            s_next, r_next, term_next, trunc_next, _ = vec_next.step(act)
            if term_same[0] or trunc_same[0]:
                # NEXT_STEP returns terminal obs (door cell 1) before resetting, whereas SAME_STEP already reset
                self.assertEqual(int(s_next[0]), 1)
                self.assertTrue(term_next[0])
                # Note: SAME_STEP already reset to a non-key state, and next step in NEXT_STEP wastes a step
                _, r_after, term_after, trunc_after, _ = vec_next.step(act)
                self.assertEqual(r_after[0], 0.0)
                self.assertFalse(term_after[0])
                self.assertFalse(trunc_after[0])
                break

        vec_same.close()
        vec_next.close()


class TestNumpy2AndPyTorch2Compatibility(unittest.TestCase):
    def test_ragged_dump_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            trajectories = {
                "states": [[1, 2, 3], [4, 5, 6, 7, 8]],
                "actions": [[0, 1, 2], [3, 4, 0, 1, 2]],
                "rewards": [[0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0, 1.0]],
            }
            fname = dump_trajectories(tmpdir, "test", trajectories)
            with np.load(os.path.join(tmpdir, fname), allow_pickle=False) as loaded:
                self.assertEqual(loaded["states"].dtype, np.int64)
                self.assertEqual(loaded["actions"].dtype, np.int64)
                self.assertEqual(loaded["rewards"].dtype, np.float32)
                np.testing.assert_array_equal(loaded["states"], np.array([1, 2, 3, 4, 5, 6, 7, 8]))

            # Save metadata and test load_learning_histories + SequenceDataset
            import json

            with open(os.path.join(tmpdir, "metadata.metadata"), "w") as f:
                json.dump(
                    {
                        "algorithm": "opt-eps",
                        "label": "label",
                        "ordered_trajectories": [fname],
                        "goal": [[[0, 0], [0, 1]]],
                    },
                    f,
                )
            histories = load_learning_histories(tmpdir)
            self.assertEqual(len(histories), 1)
            self.assertEqual(histories[0]["states"].shape, (8,))
            self.assertEqual(histories[0]["rewards"].dtype, np.float32)

            ds = SequenceDataset(runs_path=tmpdir, seq_len=4, subsample=1)
            self.assertEqual(len(ds), 4)
            s, a, r = ds[0]
            self.assertEqual(s.shape, (4,))
            self.assertEqual(a.shape, (4,))
            self.assertEqual(r.shape, (4,))

    def test_generate_data_and_calc_target_return_multiprocessing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            train_goals, test_goals = generate_data(
                env_name="DarkKey2Door-v0",
                savedir=tmpdir,
                num_train_goals=2,
                num_test_goals=2,
                hist_per_goal=5,
                max_eps=0.0,
                seed=42,
            )
            self.assertEqual(len(train_goals), 2)
            self.assertEqual(len(test_goals), 2)

            ret = calculate_eps_reward(
                goals=train_goals, env_name="DarkKey2Door-v0", eps=0.0, n_episodes=5
            )
            self.assertAlmostEqual(float(ret), 2.0, places=5)

    def test_amp_cpu_step_and_eval_in_context(self):
        model = ADTransformer(
            num_states=81,
            num_actions=5,
            seq_len=16,
            embedding_dim=16,
            hidden_dim=32,
            num_layers=1,
            num_heads=2,
        )
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        states = torch.randint(0, 81, (2, 16), dtype=torch.long)
        actions = torch.randint(0, 5, (2, 16), dtype=torch.long)
        rewards = torch.zeros((2, 16), dtype=torch.float32)

        with torch.amp.autocast("cpu", enabled=False):
            logits = model(states=states, actions=actions, rewards=rewards)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), actions.flatten())

        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()

        train_goals = np.array([[[0, 0], [0, 1]], [[1, 1], [1, 2]]])
        test_goals = np.array([[[2, 2], [2, 3]], [[3, 3], [3, 4]]])
        eval_goals = train_goals.tolist() + test_goals.tolist()

        model.eval()
        eval_info, debug_info = evaluate_in_context(
            env_name="DarkKey2Door-v0",
            model=model,
            goals=eval_goals,
            eval_episodes=2,
            seed=42,
        )
        self.assertEqual(len(eval_info), 4)
        for v in eval_info.values():
            self.assertEqual(len(v), 2)

        tmp_env = gym.make("DarkKey2Door-v0")
        ev_tr, ev_te, dbg_tr, dbg_te = split_info_debug(
            eval_info, debug_info, train_goals, test_goals, env=tmp_env
        )
        tmp_env.close()
        self.assertEqual(len(ev_tr), 2)
        self.assertEqual(len(ev_te), 2)
        self.assertEqual(dbg_tr["states"].shape[0], 16)
        self.assertEqual(dbg_te["states"].shape[0], 16)


if __name__ == "__main__":
    unittest.main()
