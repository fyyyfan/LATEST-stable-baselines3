import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.stats import poisson

try:
    from .coreForSat import (
        Time,
        Walker,
        SatelliteWorld,
        IoTDevice,
        SatMECNode,
        Task,
        CloudServer,
    )
except ImportError:
    from coreForSat import (
        Time,
        Walker,
        SatelliteWorld,
        IoTDevice,
        SatMECNode,
        Task,
        CloudServer,
    )


class SatelliteSingleAgentEnvDQN(gym.Env):
    """
    适配 DQN 算法的单智能体卫星网络任务卸载环境。

    与 MaskablePPO 版本 (SatelliteSingleAgentEnv) 的核心区别:
        1. 动作空间: Discrete(B)，每步为单个任务做卸载决策
           B = M + 2: 本地(0) / 卫星1..M / 云端(M+1)
        2. 步进粒度: 每步处理一个任务（原版每步处理一个时隙的所有任务）
           当任务池耗尽时自动推进物理时钟、处理卫星队列并生成新任务。
        3. 无效动作处理: DQN 不支持动作掩码，当输出的动作违反约束时，
           环境自动将其替换为本地执行（target=0），并施加额外惩罚
           以引导网络学会避免选择无效动作。
    """

    def __init__(self, render_mode=None,
                 num_satellites: int = 5,
                 num_users: int = 10,
                 lambda0: float = 0.5,
                 I_max: int | None = None,
                 poisson_quantile: float = 0.95,
                 max_steps: int = 100,
                 env_update_interval: int = 5,
                 invalid_action_penalty: float = 0.2,
                 verbose: bool = True,
                 ):
        super().__init__()

        # ===================== 环境规模参数 =====================
        self.num_satellites = num_satellites
        self.num_users = num_users
        self.lambda0 = lambda0
        self.max_steps = max_steps
        self.env_update_interval = env_update_interval
        self.invalid_action_penalty = invalid_action_penalty
        self.verbose = verbose

        # ===================== 动作空间设计 =====================
        # B = M+2: 本地(0) + M颗卫星(1..M) + 云端(M+1)
        self.B = self.num_satellites + 2

        self.mu = self.num_users * self.lambda0
        if I_max is not None:
            self.I_max = I_max
        else:
            self.I_max = int(poisson.ppf(poisson_quantile, self.mu))
            self.I_max = max(self.I_max, 1)

        # DQN: 单一离散动作空间，每步为一个任务选择卸载目标
        self.action_space = spaces.Discrete(self.B)

        if self.verbose:
            print(f"[DQN Env Init] M={self.num_satellites}, N={self.num_users}, "
                  f"λ0={self.lambda0}, μ={self.mu}, I_max={self.I_max}, "
                  f"B={self.B}, action_space=Discrete({self.B})")

        # ===================== 观测空间设计 =====================
        # 单任务特征: [task_size, cycles, deadline]            → 3 维
        # 候选节点状态: B 个目标 × [距离, 传输速率, 计算资源]  → B * 3 维
        # 卫星队列利用率: M 颗卫星                             → M 维
        self.obs_task_dim = 3
        self.obs_candi_state_dim = 3
        obs_size = (self.obs_task_dim
                    + self.B * self.obs_candi_state_dim
                    )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        # ===================== 奖励权重 =====================
        self.delay_weight = 1.0
        self.energy_weight = 1.0
        self.overflow_penalty = 1.0

        self.delay_min = 0.05
        self.delay_max = 0.30
        self.energy_min = 0.02
        self.energy_max = 1.0

        self._delay_ema = 0.1
        self._energy_ema = 0.3
        self._ema_alpha = 0.02

        # ===================== 运行时状态 =====================
        self.current_timeslot = 0
        self.render_mode = render_mode
        self.world: SatelliteWorld | None = None
        self.cloud: CloudServer | None = None

        # 当前时隙的任务池 & 正在决策的单个任务
        self.current_task_pool: list[tuple[IoTDevice, Task]] = []
        self.current_device: IoTDevice | None = None
        self.current_task: Task | None = None

    # ======================== 观测 ========================

    def _get_obs(self) -> np.ndarray:
        """
        构造单任务观测向量:
        [ task_size, cycles, deadline,                       ← 当前任务特征 (3)
          candi_0_dist, candi_0_rate, candi_0_f,             ← B 个候选节点 (B×3)
          ...,
          sat_0_util, ..., sat_{M-1}_util ]                  ← 卫星队列利用率 (M)
        """
        if self.world is None or self.current_task is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        device = self.current_device
        task = self.current_task
        obs_parts = []

        # 1. 当前任务特征
        task_features = np.array([
            float(task.task_size) / 1e2,
            float(task.total_cpu_cycles()) * 10,
            float(task.delay_requirement),
        ], dtype=np.float32)
        obs_parts.append(task_features)

        # 2. 候选节点状态
        device_best_sat = self.world._update_device_current_sat(device)
        cloud_current_sat = (self.world.cloud_server.current_sat
                             if self.world.cloud_server else None)
        cloud_f = (self.world.cloud_server.f_cloud
                   if self.world.cloud_server else 0.0)

        candi_features = np.zeros(
            self.B * self.obs_candi_state_dim, dtype=np.float32)
        for target in range(self.B):
            offset = target * self.obs_candi_state_dim

            if target == 0:
                candi_features[offset] = 0.0
                candi_features[offset + 1] = 0.0
                candi_features[offset + 2] = device.f_local

            elif 1 <= target <= self.num_satellites:
                sat_idx = target - 1
                sat = self.world.satellites[sat_idx]
                visibility_dist = self.world.user_sat_visibility.get(
                    (device.id, sat_idx), -1)
                if visibility_dist > 0:
                    candi_features[offset] = visibility_dist / 1e3
                    candi_features[offset + 1] = (
                        self.world._transmission_rate(
                            device, task, sat) / 1e6)
                else:
                    candi_features[offset] = 0.0
                    candi_features[offset + 1] = 0.0
                candi_features[offset + 2] = sat.comp_resource

            else:
                if device_best_sat is None or cloud_current_sat is None:
                    candi_features[offset] = 0.0
                    candi_features[offset + 1] = 0.0
                else:
                    candi_features[offset] = (
                        self.world.get_backhaul_distance(
                            device, self.world.cloud_server,
                            device_best_sat) / 1e3)
                    candi_features[offset + 1] = (
                        self.world._transmission_rate(
                            self.world.cloud_server, task,
                            cloud_current_sat) / 1e6)
                candi_features[offset + 2] = cloud_f
        obs_parts.append(candi_features)

        # # 3. 卫星队列利用率 (queue_backlog / buffer_capacity)
        # sat_util = np.zeros(self.num_satellites, dtype=np.float32)
        # for idx in range(self.num_satellites):
        #     sat = self.world.satellites[idx]
        #     if isinstance(sat, SatMECNode) and sat.buffer_capacity > 0:
        #         sat_util[idx] = sat.queue_backlog / sat.buffer_capacity
        # obs_parts.append(sat_util)

        return np.concatenate(obs_parts).astype(np.float32)

    # ======================== 无效动作检测与替换 ========================

    def _is_action_valid(self, device: IoTDevice, task: Task,
                         action: int) -> bool:
        """
        检查动作是否满足物理约束（与 MaskablePPO 版 action_masks 逻辑一致）。
        约束:
        - 卫星可见性: 设备必须在目标卫星的可见范围内
        - 卫星容量: 缓冲区不能溢出
        - 云端可达: 设备至少有一颗可见卫星作为接入星
        """
        if action == 0:
            return True

        if 1 <= action <= self.num_satellites:
            sat_idx = action - 1
            sat = self.world.satellites[sat_idx]
            if not isinstance(sat, SatMECNode):
                return False
            if device not in sat.visible_user:
                return False
            if sat.queue_backlog + task.total_cpu_cycles() > sat.buffer_capacity:
                return False
            return True

        if action == self.num_satellites + 1:
            return self.world._update_device_current_sat(device) is not None

        return False

    def _get_fallback_action(self, device: IoTDevice, task: Task) -> int:
        """启发式回退策略: 将无效动作替换为本地执行。"""
        return 0

    # ======================== 信息 ========================

    def _get_info(self) -> dict:
        return {"current_timeslot": self.current_timeslot}

    # ======================== reset ========================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_timeslot = 0
        self.current_task_pool = []
        self.current_device = None
        self.current_task = None

        # 1. 创建物理世界时间
        start_time = Time(year=2024, month=1, day=3, hour=8, minute=0, second=0.0)

        # 2. 创建 Walker 星座与卫星
        walker = Walker(
            num_sats=self.num_satellites,
            h=7000,
            angle=51.664,
            P_num=1,
            sat_tran_power=np.random.randint(5, 15, self.num_satellites),
            sat_tran_gain=np.random.randint(30, 45, self.num_satellites),
            sat_rec_gain=np.random.randint(36, 51, self.num_satellites),
            sat_comp_resource=np.random.randint(2, 8, self.num_satellites),
            sat_kappa_sat=[1e-28] * self.num_satellites,
            sat_buffer_capacity=[10] * self.num_satellites,
        )
        satellites = walker.create_satellites()

        # 3. 创建世界对象并挂载卫星
        self.world = SatelliteWorld(walker, start_time)
        self.world.satellites = satellites

        # 4. 创建 IoT 设备
        self.world.user_clusters = []
        for uid in range(self.num_users):
            device = IoTDevice(
                id=uid,
                lon=int(np.random.uniform(100, 130)),
                lat=int(np.random.uniform(40, 55)),
                lambda0=self.lambda0,
                f_local=2,
                p_tx=0.5,
                kappa_ue=3e-28
            )
            self.world.user_clusters.append(device)

        # 5. 创建云端服务器
        self.world.cloud_server = CloudServer(
            id=self.num_users,
            lon=120,
            lat=45,
            f_cloud=10
        )

        # 6. 初始拓扑/可见性更新
        self.world._update_link_states(self.world.current_time)
        self.world._update_visibility_matrix(self.world.current_time)
        self.world._update_cloud_current_sat(self.world.cloud_server)

        # 7. 生成首批任务并弹出第一个待决策任务
        self._generate_and_collect_tasks()
        self._prepare_next_task()

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    # ======================== step ========================

    def step(self, action):
        assert self.world is not None, "Call reset() first."
        action = int(action)
        w = self.world

        # 若当前无任务（极端情况：泊松到达为零），推进到有任务或回合结束
        if self.current_task is None:
            self._prepare_next_task()
            if self.current_task is None:
                terminated = self.current_timeslot >= self.max_steps
                return (self._get_obs(), 0.0, terminated, False,
                        self._get_info())

        device = self.current_device
        task = self.current_task

        if self.verbose:
            print(f"\n[Timeslot {self.current_timeslot}] "
                  f"设备{device.id}, task_size={task.task_size:.0f}, "
                  f"action={action}")

        # ===== 1. 无效动作检测与替换 =====
        action_replaced = False
        original_action = action
        if not self._is_action_valid(device, task, action):
            action = self._get_fallback_action(device, task)
            action_replaced = True
            if self.verbose:
                print(f"  [无效动作] {original_action} → 替换为 " f"{action} (本地执行)")

        # ===== 2. 执行卸载（物理逻辑与原版完全一致） =====
        delay, energy, overflow = self._execute_offload(
            device, task, action, w)

        if self.verbose:
            print(f"  delay={delay:.4f}s, energy={energy:.4f}J, "
                  f"overflow={overflow}")

        # ===== 3. 计算奖励 =====
        task_cost = self.delay_weight * delay + 0.5 * energy
        if overflow:
            task_cost += self.overflow_penalty
        reward = -task_cost
        if action_replaced:
            reward -= self.invalid_action_penalty

        # EMA 统计（仅用于日志/监控）
        self._delay_ema += self._ema_alpha * (delay - self._delay_ema)
        self._energy_ema += self._ema_alpha * (energy - self._energy_ema)

        # ===== 4. 推进到下一个任务 =====
        self._advance_to_next_task()

        # ===== 5. 终止判断 =====
        terminated = self.current_timeslot >= self.max_steps

        observation = self._get_obs()
        info = self._get_info()
        info.update({
            "delay": float(delay),
            "energy": float(energy),
            "overflow": overflow,
            "action_replaced": action_replaced,
            "original_action": original_action,
            "actual_action": action,
            "delay_ema": float(self._delay_ema),
            "energy_ema": float(self._energy_ema),
        })

        return observation, float(reward), terminated, False, info

    # ======================== 任务池管理 / 时隙推进 ========================

    def _generate_and_collect_tasks(self):
        """让所有设备生成新任务并收集到任务池（与原版一致）。"""
        assert self.world is not None
        for device in self.world.user_clusters:
            device.generate_tasks(tau=self.world.dt)

        self.current_task_pool = []
        cnt = 0
        for device in self.world.user_clusters:
            while device.task_queue and len(self.current_task_pool) < self.I_max:
                task = device.task_queue.pop(0)
                self.current_task_pool.append((device, task))
                cnt += 1
            if len(self.current_task_pool) >= self.I_max:
                break
        if self.verbose:
            print(f"[任务生成] 收集了 {cnt} 个新任务到任务池 "
                  f"(I_max={self.I_max})")

    def _prepare_next_task(self):
        """
        从任务池弹出下一个任务。
        若池为空，则推进物理时隙直到有任务可决策或回合结束。
        """
        if self.current_task_pool:
            self.current_device, self.current_task = \
                self.current_task_pool.pop(0)
            return

        while self.current_timeslot < self.max_steps:
            self._advance_timeslot()
            if self.current_task_pool:
                self.current_device, self.current_task = \
                    self.current_task_pool.pop(0)
                return

        self.current_device, self.current_task = None, None

    def _advance_to_next_task(self):
        """当前任务决策完毕后，推进到下一个待决策任务。"""
        if self.current_task_pool:
            self.current_device, self.current_task = \
                self.current_task_pool.pop(0)
            return
        # 任务池耗尽 → 通过推进时隙获取新任务
        self._prepare_next_task()

    def _advance_timeslot(self):
        """
        推进一个物理时隙:
        - 更新世界时钟
        - 处理各卫星队列（消耗 dt 秒的计算量）
        - 周期性更新拓扑/可见性
        - 生成新一批任务
        """
        self.current_timeslot += 1
        w = self.world

        # 更新时钟
        w.world_step += 1
        w.current_time.second += w.dt
        if w.current_time.second >= 60:
            w.current_time.minute += int(w.current_time.second // 60)
            w.current_time.second = w.current_time.second % 60
        if w.current_time.minute >= 60:
            w.current_time.hour += int(w.current_time.minute // 60)
            w.current_time.minute = w.current_time.minute % 60
        if w.current_time.hour >= 24:
            w.current_time.day += int(w.current_time.hour // 24)
            w.current_time.hour = w.current_time.hour % 24

        if self.verbose:
            print(f"[时隙推进] timeslot={self.current_timeslot}, "
                  f"time={w.current_time.hour}:{w.current_time.minute}"
                  f":{w.current_time.second:.1f}")

        # 处理卫星队列
        for sat in w.satellites[:self.num_satellites]:
            if isinstance(sat, SatMECNode):
                sat.process_queue(w.dt)

        # 周期性拓扑更新
        if self.current_timeslot % self.env_update_interval == 0:
            w._update_link_states(w.current_time)
            w._update_visibility_matrix(w.current_time)
            w._update_cloud_current_sat(w.cloud_server)

        # 生成新任务
        self._generate_and_collect_tasks()

    # ======================== 卸载执行（物理逻辑与原版完全一致） ========

    def _execute_offload(self, device: IoTDevice, task: Task,
                         target: int, w: SatelliteWorld
                         ) -> tuple[float, float, bool]:
        """
        执行单个任务的卸载决策，并更新设备/卫星节点资源占用。
        物理计算逻辑与 MaskablePPO 版 SatelliteSingleAgentEnv 完全相同。

        Returns:
            (delay, energy, overflow_flag)
        """
        delay = 0.0
        energy = 0.0
        overflow = False

        M = self.num_satellites

        # ---------- 本地执行 ----------
        if target == 0:
            delay = w.compute_local_delay(device, task)
            energy = w.compute_local_energy(device, task)

        # ---------- 卸载到卫星 ----------
        elif 1 <= target <= M:
            sat_idx = target - 1
            sat = w.satellites[sat_idx]
            assert isinstance(sat, SatMECNode)

            device.current_sat = sat
            device_was_in_service = device in sat.service_users
            if not device_was_in_service:
                sat.service_users.append(device)

            delay = w.compute_edge_delay(device, task, sat)
            energy = w.compute_edge_energy(device, task, sat)

            arrival_cycles = task.total_cpu_cycles()
            overflow = sat.enqueue_task(device, arrival_cycles)

            if overflow and self.verbose:
                print(f"  [入队失败] 设备{device.id}→卫星{sat.id} "
                      f"缓冲区溢出")
                has_other_tasks = any(
                    d is device for d, _ in sat.task_queue)
                if device in sat.service_users and not has_other_tasks:
                    sat.service_users.remove(device)

        # ---------- 卸载到云端 ----------
        elif target == M + 1:
            device.current_sat = w._update_device_current_sat(device)
            if w.cloud_server is not None:
                if w.cloud_server.current_sat is None and self.verbose:
                    print("  云端当前卫星为None")
                delay = w.compute_cloud_total_delay(
                    device, task, w.cloud_server)
                energy = w.compute_cloud_energy(
                    device, task, w.cloud_server)

        if delay > task.delay_requirement:
            overflow = True

        return delay, energy, overflow

    # ======================== 渲染 / 关闭 ========================

    def render(self):
        if self.render_mode == "human":
            task_info = "None"
            if self.current_task is not None:
                task_info = (f"设备{self.current_device.id}, "
                             f"size={self.current_task.task_size:.0f}")
            print(f"[Timeslot {self.current_timeslot}] "
                  f"pool_size={len(self.current_task_pool)}, "
                  f"current_task: {task_info}")
        elif self.render_mode == "rgb_array":
            return np.zeros((100, 100, 3), dtype=np.uint8)

    def close(self):
        pass
