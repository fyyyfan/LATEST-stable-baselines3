"""
DQN 训练脚本 —— 卫星网络任务卸载环境（PPO 对比实验）
=================================================================

功能：
  1. 使用 DQN 训练 SatelliteSingleAgentEnvDQN
  2. 通过自定义 Callback 将环境指标写入 TensorBoard
  3. 使用 EvalCallback 定期评估并保存最佳模型

与 MaskablePPO 训练脚本的关键差异：
  - DQN 不支持动作掩码，无效动作由环境替换为本地执行并施加额外惩罚
  - DQN 每步仅决策单个任务（细粒度步进），步数远多于 PPO
  - DQN 使用经验回放缓冲区 (replay buffer)，不支持多环境并行 (n_envs=1)
  - 通过 ε-greedy 策略实现探索

运行：
  cd train && python train_satellite_DQN.py

TensorBoard 可视化：
  tensorboard --logdir=./train/satellite_dqn_logs/
"""

from __future__ import annotations

import sys
import os
import time
from pathlib import Path

import numpy as np

# ── 确保 environment 包可导入 ──────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "environment"))

from environment.satellite_single_agent_envDQN import SatelliteSingleAgentEnvDQN

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, sync_envs_normalization


# =====================================================================
# 1. 自定义 Callback —— 评估环境：记录环境指标到 TensorBoard
# =====================================================================
class SatelliteDQNEvalCallback(EvalCallback):
    """
    扩展 EvalCallback，在评估时额外记录
    eval/avg_delay_per_task 和 eval/avg_energy_per_task。

    DQN 环境每步处理单个任务，info 中的 delay/energy 已是单任务粒度，
    直接在 episode 内求均值即可。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._eval_ep_delays: list[float] = []
        self._eval_ep_energies: list[float] = []
        self._eval_ep_invalid_ratios: list[float] = []
        self._cur_delay: dict[int, float] = {}
        self._cur_energy: dict[int, float] = {}
        self._cur_steps: dict[int, int] = {}
        self._cur_invalid: dict[int, int] = {}

    def _collect_eval_metrics(self, locals_dict, globals_dict):
        """在 evaluate_policy 每个 step 后被调用，积累指标。"""
        self._log_success_callback(locals_dict, globals_dict)

        info = locals_dict["info"]
        done = locals_dict["done"]
        i = locals_dict.get("i", 0)

        self._cur_delay.setdefault(i, 0.0)
        self._cur_energy.setdefault(i, 0.0)
        self._cur_steps.setdefault(i, 0)
        self._cur_invalid.setdefault(i, 0)

        self._cur_delay[i] += info.get("delay", 0.0)
        self._cur_energy[i] += info.get("energy", 0.0)
        self._cur_steps[i] += 1
        if info.get("action_replaced", False):
            self._cur_invalid[i] += 1

        if done:
            n = self._cur_steps[i]
            if n > 0:
                self._eval_ep_delays.append(self._cur_delay[i] / n)
                self._eval_ep_energies.append(self._cur_energy[i] / n)
                self._eval_ep_invalid_ratios.append(self._cur_invalid[i] / n)
            self._cur_delay[i] = 0.0
            self._cur_energy[i] = 0.0
            self._cur_steps[i] = 0
            self._cur_invalid[i] = 0

    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way"
                    ) from e

            self._is_success_buffer = []
            self._eval_ep_delays = []
            self._eval_ep_energies = []
            self._eval_ep_invalid_ratios = []
            self._cur_delay = {}
            self._cur_energy = {}
            self._cur_steps = {}
            self._cur_invalid = {}

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._collect_eval_metrics,
            )

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    **kwargs,
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = float(mean_reward)

            if self.verbose > 0:
                print(
                    f"Eval num_timesteps={self.num_timesteps}, "
                    f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}"
                )
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")

            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/mean_ep_length", mean_ep_length)

            if len(self._eval_ep_delays) > 0:
                mean_delay = float(np.mean(self._eval_ep_delays))
                mean_energy = float(np.mean(self._eval_ep_energies))
                mean_invalid = float(np.mean(self._eval_ep_invalid_ratios))
                self.logger.record("eval/avg_delay_per_task", mean_delay)
                self.logger.record("eval/avg_energy_per_task", mean_energy)
                self.logger.record("eval/invalid_action_ratio", mean_invalid)
                if self.verbose > 0:
                    print(
                        f"Eval avg_delay_per_task={mean_delay:.4f}, "
                        f"avg_energy_per_task={mean_energy:.4f}, "
                        f"invalid_action_ratio={mean_invalid:.2%}"
                    )

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose > 0:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            self.logger.record(
                "time/total_timesteps", self.num_timesteps, exclude="tensorboard"
            )
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose > 0:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(
                        os.path.join(self.best_model_save_path, "best_model_20users")
                    )
                self.best_mean_reward = float(mean_reward)
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training


# =====================================================================
# 2. 自定义 Callback —— 训练环境：记录环境特有指标到 TensorBoard
# =====================================================================
class SatelliteDQNMetricsCallback(BaseCallback):
    """
    DQN 训练指标记录回调。

    DQN 环境每步处理单个任务，info 中包含：
      delay, energy, overflow, action_replaced, delay_ema, energy_ema

    由于 DQN 仅支持 n_envs=1，不需要多环境聚合逻辑。
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episode_reward = 0.0
        self._episode_length = 0
        self._episode_count = 0
        self._episode_delay_sum = 0.0
        self._episode_energy_sum = 0.0
        self._episode_overflow_count = 0
        self._episode_invalid_count = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [{}])
        rewards = self.locals.get("rewards", np.zeros(1))
        dones = self.locals.get("dones", np.zeros(1, dtype=bool))

        info = infos[0]
        reward = float(rewards[0])
        done = bool(dones[0])

        delay = info.get("delay", 0.0)
        energy = info.get("energy", 0.0)
        overflow = info.get("overflow", False)
        action_replaced = info.get("action_replaced", False)

        self.logger.record("env/step_reward", reward)
        self.logger.record("env/step_delay", delay)
        self.logger.record("env/step_energy", energy)

        self._episode_reward += reward
        self._episode_length += 1
        self._episode_delay_sum += delay
        self._episode_energy_sum += energy
        if overflow:
            self._episode_overflow_count += 1
        if action_replaced:
            self._episode_invalid_count += 1

        if done:
            self._episode_count += 1
            ep_len = self._episode_length

            self.logger.record("env/episode_reward", self._episode_reward)
            self.logger.record("env/episode_length", ep_len)
            self.logger.record("env/episode_count", self._episode_count)
            if ep_len > 0:
                self.logger.record("env/avg_delay_per_task",
                                   self._episode_delay_sum / ep_len)
                self.logger.record("env/avg_energy_per_task",
                                   self._episode_energy_sum / ep_len)
                self.logger.record("env/overflow_ratio",
                                   self._episode_overflow_count / ep_len)
                self.logger.record("env/invalid_action_ratio",
                                   self._episode_invalid_count / ep_len)

            if "delay_ema" in info:
                self.logger.record("env/delay_ema", info["delay_ema"])
                self.logger.record("env/energy_ema", info["energy_ema"])

            if self.verbose >= 1:
                print(
                    f"[Episode {self._episode_count}] "
                    f"reward={self._episode_reward:.2f}, "
                    f"length={ep_len}, "
                    f"avg_delay={self._episode_delay_sum / max(ep_len, 1):.4f}, "
                    f"invalid={self._episode_invalid_count}/{ep_len}"
                )

            self._episode_reward = 0.0
            self._episode_length = 0
            self._episode_delay_sum = 0.0
            self._episode_energy_sum = 0.0
            self._episode_overflow_count = 0
            self._episode_invalid_count = 0

        return True


# =====================================================================
# 3. 环境工厂函数
# =====================================================================
def make_single_env(num_satellites: int = 4,
                    num_users: int = 10,
                    lambda0: float = 0.5,
                    I_max: int | None = None,
                    max_steps: int = 100,
                    env_update_interval: int = 5,
                    invalid_action_penalty: float = 0.2,
                    verbose: bool = True) -> SatelliteSingleAgentEnvDQN:
    """创建单个 DQN 环境实例。"""
    return SatelliteSingleAgentEnvDQN(
        num_satellites=num_satellites,
        num_users=num_users,
        lambda0=lambda0,
        I_max=I_max,
        max_steps=max_steps,
        env_update_interval=env_update_interval,
        invalid_action_penalty=invalid_action_penalty,
        verbose=verbose,
    )


def make_eval_env(seed: int = 10042, **env_kwargs) -> DummyVecEnv:
    """
    创建评估用向量化环境（DQN 仅支持 n_envs=1）。
    """
    env_kwargs.setdefault("verbose", False)

    def _make():
        env = SatelliteSingleAgentEnvDQN(**env_kwargs)
        env.reset(seed=seed)
        return env

    return DummyVecEnv([_make])


# =====================================================================
# 4. 训练主函数
# =====================================================================
def train(
    # ── 环境参数（与 PPO 保持一致） ──
    num_satellites: int = 4,
    num_users: int = 10,
    lambda0: float = 0.5,
    I_max: int | None = 8,
    max_steps: int = 60,
    env_update_interval: int = 5,
    invalid_action_penalty: float = 0.2,
    # ── 训练规模参数（以物理时隙为单位，与 PPO 直接对比） ──
    total_timeslots: int = 200_000,
    eval_freq_timeslots: int = 5_000,
    n_eval_episodes: int = 5,
    # ── DQN 算法超参数 ──
    learning_rate: float = 3e-4,
    buffer_size_timeslots: int = 20_000,
    learning_starts_timeslots: int = 200,
    batch_size: int = 256,
    tau: float = 1.0,
    gamma: float = 0.99,
    train_freq: int = 4,
    gradient_steps: int = 1,
    target_update_interval_timeslots: int = 400,
    exploration_fraction: float = 0.15,
    exploration_initial_eps: float = 1.0,
    exploration_final_eps: float = 0.05,
    # ── 网络结构 ──
    net_arch: list[int] | None = None,
    # ── 日志 / 保存 ──
    log_dir: str = "./satellite_dqn_logs/",
    save_dir: str = "./satellite_dqn_models/",
    seed: int = 42,
    verbose: int = 1,
):
    """
    DQN 完整训练流程：
      1. 创建训练环境 & 评估环境（各 1 个，DQN 不支持多环境并行）
      2. 根据步进粒度差异自动换算训练参数
      3. 构建 DQN 模型
      4. 挂载自定义回调 + 评估回调
      5. 训练 & 保存最终模型

    步进粒度适配（与 PPO 对比实验的核心）：
      PPO: 1 step = 1 timeslot，批量处理该时隙所有任务
      DQN: 1 step = 1 task，单任务决策后推进

      为保证两种算法经历相同的物理模拟时长，本函数所有
      "训练规模"参数均以 **物理时隙 (timeslot)** 为单位输入，
      内部自动乘以 avg_tasks_per_slot 换算为 DQN 实际 step 数。

      avg_tasks_per_slot ≈ min(num_users × lambda0 * dt, I_max)
    """
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    # ================================================================
    # 步进粒度换算：timeslot → DQN step
    # ================================================================
    mu = num_users * lambda0 * 2 #dt=2
    avg_tasks_per_slot = mu
    if I_max is not None:
        avg_tasks_per_slot = min(avg_tasks_per_slot, float(I_max))
    avg_tasks_per_slot = max(avg_tasks_per_slot, 1.0)

    S = avg_tasks_per_slot  # 缩放因子

    total_timesteps      = int(total_timeslots * S)
    eval_freq            = int(eval_freq_timeslots * S)
    buffer_size          = int(buffer_size_timeslots * S)
    learning_starts      = int(learning_starts_timeslots * S)
    target_update_interval = int(target_update_interval_timeslots * S)

    env_kwargs = dict(
        num_satellites=num_satellites,
        num_users=num_users,
        lambda0=lambda0,
        I_max=I_max,
        max_steps=max_steps,
        env_update_interval=env_update_interval,
        invalid_action_penalty=invalid_action_penalty,
    )

    # ── 创建训练环境（DQN: n_envs=1） ──
    print("=" * 60)
    print("  创建训练环境 (DQN, n_envs=1)")
    print("=" * 60)
    train_env = DummyVecEnv([
        lambda: SatelliteSingleAgentEnvDQN(**{**env_kwargs, "verbose": False})
    ])

    # ── 创建评估环境 ──
    eval_env = make_eval_env(seed=seed + 10000, **env_kwargs)

    # ── 步进粒度换算详情 ──
    dqn_ep_steps = int(max_steps * S)
    print(f"\n  ┌─── 步进粒度换算 (timeslot → DQN step) ───┐")
    print(f"  │ μ = num_users × λ0 = {num_users} × {lambda0} = {mu}")
    print(f"  │ avg_tasks_per_slot ≈ min(μ, I_max) = min({mu}, {I_max}) = {S:.1f}")
    print(f"  │ 缩放因子 S = {S:.1f}")
    print(f"  │")
    print(f"  │ PPO episode  = max_steps = {max_steps} steps")
    print(f"  │ DQN episode ≈ max_steps × S = {max_steps} × {S:.0f} = {dqn_ep_steps} steps")
    print(f"  │")
    print(f"  │ total_timeslots      = {total_timeslots:>10,}")
    print(f"  │ → total_timesteps    = {total_timesteps:>10,}  (×{S:.0f})")
    print(f"  │ eval_freq_timeslots  = {eval_freq_timeslots:>10,}")
    print(f"  │ → eval_freq          = {eval_freq:>10,}  (×{S:.0f})")
    print(f"  │ buffer_size_timeslots= {buffer_size_timeslots:>10,}")
    print(f"  │ → buffer_size        = {buffer_size:>10,}  (×{S:.0f})")
    print(f"  │ learning_starts_ts   = {learning_starts_timeslots:>10,}")
    print(f"  │ → learning_starts    = {learning_starts:>10,}  (×{S:.0f})")
    print(f"  │ target_update_ts     = {target_update_interval_timeslots:>10,}")
    print(f"  │ → target_update_intv = {target_update_interval:>10,}  (×{S:.0f})")
    print(f"  └────────────────────────────────────────────┘")

    # ── 打印环境信息 ──
    print(f"\n  动作空间: {train_env.action_space}")
    print(f"  观测空间: {train_env.observation_space}")
    print(f"  Exploration: ε {exploration_initial_eps} → {exploration_final_eps} "
          f"(前 {exploration_fraction*100:.0f}% timesteps)")

    # ── 网络结构 ──
    if net_arch is None:
        net_arch = [256, 256]

    policy_kwargs = dict(net_arch=net_arch)

    # ── 构建模型 ──
    print("\n" + "=" * 60)
    print("  构建 DQN 模型")
    print("=" * 60)

    model = DQN(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        batch_size=batch_size,
        tau=tau,
        gamma=gamma,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        target_update_interval=target_update_interval,
        exploration_fraction=exploration_fraction,
        exploration_initial_eps=exploration_initial_eps,
        exploration_final_eps=exploration_final_eps,
        policy_kwargs=policy_kwargs,
        tensorboard_log=log_dir,
        verbose=verbose,
        seed=seed,
    )

    print(f"  策略网络: {model.policy}")
    print(f"  设备: {model.device}")
    print(f"  网络结构: {net_arch}")

    # ── 回调 ──
    metrics_callback = SatelliteDQNMetricsCallback(verbose=verbose)

    eval_callback = SatelliteDQNEvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=os.path.join(log_dir, "eval_results"),
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        verbose=verbose,
    )

    callback = CallbackList([metrics_callback, eval_callback])

    # ── 训练 ──
    print("\n" + "=" * 60)
    print(f"  开始训练 (total_timeslots={total_timeslots}, "
          f"total_timesteps={total_timesteps}, S={S:.0f})")
    print("=" * 60)

    t0 = time.time()
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        log_interval=10,
        tb_log_name="DQN_Satellite",
    )
    elapsed = time.time() - t0
    print(f"\n  训练完成！用时 {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print(f"  等效速度: {total_timesteps / elapsed:.0f} timesteps/s "
          f"({total_timesteps / elapsed / S:.0f} timeslots/s)")

    # ── 保存最终模型 ──
    final_path = os.path.join(save_dir, "final_model_20users")
    model.save(final_path)
    print(f"  最终模型已保存到: {final_path}")

    # ── 最终评估 ──
    print("\n" + "=" * 60)
    print("  最终评估")
    print("=" * 60)
    mean_reward, std_reward = evaluate_policy(
        model, eval_env,
        n_eval_episodes=20,
        deterministic=True,
    )
    print(f"  评估结果: mean_reward={mean_reward:.4f} ± {std_reward:.4f}")

    train_env.close()
    eval_env.close()

    print(f"\n  TensorBoard 可视化:")
    print(f"    tensorboard --logdir={os.path.abspath(log_dir)}")

    return model


# =====================================================================
# 5. 推理演示
# =====================================================================
def demo_inference(model_path: str, num_episodes: int = 3, **env_kwargs):
    """加载训练好的模型，进行推理演示（单环境，带详细打印）。"""
    env_kwargs.setdefault("verbose", True)
    env = make_single_env(**env_kwargs)

    model = DQN.load(model_path)

    for ep in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0
        step = 0
        invalid_count = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step += 1
            if info.get("action_replaced", False):
                invalid_count += 1
            done = terminated or truncated

        print(f"[Demo Episode {ep + 1}] steps={step}, "
              f"reward={total_reward:.4f}, "
              f"invalid_actions={invalid_count}/{step}")

    env.close()


# =====================================================================
# 6. 入口
# =====================================================================
if __name__ == "__main__":
    # PPO 参考值 (train_satellite_parallel_PPO.py):
    #   total_timesteps=1_000_000  (PPO 1 step = 1 timeslot)
    #   n_envs=4, eval_freq=10_000
    #
    # 以下训练规模参数均以 "物理时隙" 为单位，与 PPO 直接对齐。
    # 内部自动 × S (avg_tasks_per_slot ≈ 5) 换算为 DQN 实际 step 数。

    trained_model = train(
        # ── 环境（与 PPO 完全一致） ──
        num_satellites=4,
        num_users=10,
        lambda0=0.3,
        I_max=6,
        max_steps=60,
        env_update_interval=5,
        invalid_action_penalty=0.2,
        # ── 训练规模（物理时隙单位，与 PPO 对齐） ──
        total_timeslots=1_000_000,            # PPO: total_timesteps=1_000_000
        eval_freq_timeslots=10_000,           # PPO: eval_freq=10_000
        n_eval_episodes=5,
        # ── DQN 算法超参数 ──
        learning_rate=3e-4,                   # 与 PPO 一致
        buffer_size_timeslots=40_000,         # → ×S = 200_000 steps
        learning_starts_timeslots=400,        # → ×S = 2_000 steps
        batch_size=256,                       # 与 PPO 一致
        tau=1.0,
        gamma=0.99,                           # 与 PPO 一致
        train_freq=4,
        gradient_steps=1,
        target_update_interval_timeslots=400, # → ×S = 2_000 steps
        exploration_fraction=0.15,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        # ── 网络结构 ──
        net_arch=[256, 256],
        # ── 日志 ──
        log_dir="./satellite_dqn_logs/",
        save_dir="./satellite_dqn_models/",
        seed=42,
        verbose=1,
    )
