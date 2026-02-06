import gymnasium as gym
from gymnasium import spaces
import numpy as np
from scipy.stats import poisson

from .coreForSat import (
    Time,
    Walker,
    SatelliteWorld,
    IoTDevice,
    SatMECNode,
    Task,
    CloudServer,
)


class SatelliteSingleAgentEnv(gym.Env):
    """
    用于训练的单智能体卫星网络任务卸载环境。
    智能体作为全局任务调度器，在每个时隙对所有新生成的任务统一做出卸载决策。

    动作编码：
        M 颗卫星 → 每个任务有 B = M+2 种选择:
            0       : 本地执行
            1..M    : 卸载到卫星 1..M
            M+1     : 卸载到云端
        最大并发任务数 I_max，动作空间 = Discrete(B^{I_max})
        整数 action 视为 B 进制数，第 i 位 = 第 i 个任务的卸载目标。
    """
    # metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, render_mode=None,
                 num_satellites: int = 5,
                 num_users: int = 10,
                 lambda0: float = 0.5,
                 I_max: int | None = None,
                 poisson_quantile: float = 0.95,
                 max_steps: int = 100):
        super().__init__()

        # ===================== 环境规模参数 =====================
        self.num_satellites = num_satellites   # M: 卫星数
        self.num_users = num_users             # N: IoT 设备数
        self.lambda0 = lambda0                 # 单个设备任务到达率
        self.max_steps = max_steps

        # ===================== 动作空间设计 =====================
        # 每个任务的卸载选择数: 本地(0) + M颗卫星(1..M) + 云端(M+1)
        self.B = self.num_satellites + 2       # 进制基数 B = M+2

        # 计算 I_max: 最大并发任务数
        # μ = N * λ0，取泊松分布的 poisson_quantile 分位数
        self.mu = self.num_users * self.lambda0  # 所有用户单位时间内平均总任务数
        if I_max is not None:
            self.I_max = I_max
        else:
            # 自动计算: P(X ≤ I_max) ≥ poisson_quantile
            self.I_max = int(poisson.ppf(poisson_quantile, self.mu))
            self.I_max = max(self.I_max, 1)  # 至少 1

        # 动作空间大小 = B^{I_max}
        self.action_space_size = self.B ** self.I_max
        self.action_space = spaces.Discrete(self.action_space_size)

        print(f"[Env Init] M={self.num_satellites}, N={self.num_users}, "
              f"λ0={self.lambda0}, μ={self.mu}, I_max={self.I_max}, "
              f"B={self.B}, action_space_size={self.action_space_size}")

        # ===================== 观测空间设计 =====================
        # 每个卫星: [queue_backlog]                       → M 维
        # 每个待决策任务: [task_size, cycles, deadline]    → I_max * 3 维
        # 当前实际任务数                                   → 1 维
        self.obs_sat_dim = 1
        self.obs_task_dim = 3
        obs_size = (self.num_satellites * self.obs_sat_dim
                    + self.I_max * self.obs_task_dim
                    + 1)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_size,),
            dtype=np.float32
        )

        # ===================== 奖励权重 =====================
        self.delay_weight = 1.0
        self.energy_weight = 1e-6
        self.overflow_penalty = 10.0

        # ===================== 运行时状态 =====================
        self.current_step = 0
        self.render_mode = render_mode
        self.world: SatelliteWorld | None = None
        self.cloud: CloudServer | None = None

        # 当前时隙的全局任务池（在 step 中填充）
        self.current_task_pool: list[tuple[IoTDevice, Task]] = []

    # ======================== 编解码 ========================

    def encode_action(self, decisions: list[int]) -> int:
        """
        将 I_max 个卸载决策编码为单个整数（B 进制 → 十进制）。
        decisions[i] ∈ {0, 1, ..., B-1}，长度必须 == I_max。
        编码: action = Σ decisions[i] * B^i
        """
        assert len(decisions) == self.I_max
        action = 0
        for i, d in enumerate(decisions):
            action += int(d) * (self.B ** i)
        return action

    def decode_action(self, action: int) -> list[int]:
        """
        将单个整数动作解码为 I_max 个卸载决策（十进制 → B 进制各位）。
        返回 decisions[i] = 第 i 个任务的卸载目标。
        """
        decisions = []
        a = int(action)
        for _ in range(self.I_max):
            decisions.append(a % self.B)
            a //= self.B
        return decisions

    # ======================== 观测 ========================

    def _get_obs(self) -> np.ndarray:
        """
        构造观测向量 S_t：
        [sat_0_queue, ..., sat_{M-1}_queue,
         num_tasks,
         task_0_size, task_0_cycles, task_0_deadline,
         ...,
         task_{I_max-1}_size, task_{I_max-1}_cycles, task_{I_max-1}_deadline]
        不足 I_max 的任务位置用 0 填充。
        """
        if self.world is None:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        obs_parts = []

        # 1. 卫星负载
        sat_loads = np.zeros(self.num_satellites, dtype=np.float32)
        for i, sat in enumerate(self.world.satellites[:self.num_satellites]):
            if isinstance(sat, SatMECNode):
                sat_loads[i] = float(sat.queue_backlog)
        obs_parts.append(sat_loads)

        # 2. 当前任务数
        num_tasks = float(len(self.current_task_pool))
        obs_parts.append(np.array([num_tasks], dtype=np.float32))

        # 3. 每个任务的特征，不足 I_max 补零
        task_features = np.zeros(self.I_max * self.obs_task_dim, dtype=np.float32)
        for idx, (_, task) in enumerate(self.current_task_pool[:self.I_max]):
            base = idx * self.obs_task_dim
            task_features[base] = float(task.task_size)
            task_features[base + 1] = float(task.computing_requirement)
            task_features[base + 2] = float(task.delay_requirement)
        obs_parts.append(task_features)

        return np.concatenate(obs_parts).astype(np.float32)

    # ========================动作掩码============
    def _get_action_mask(self) -> np.ndarray:
        """
        生成动作掩码，标记哪些动作是有效的（True）或无效的（False）。
        
        约束条件：
        1. 每个任务只能有一个卸载目标（自然满足，因为每个任务决策是单一的）
        2. 如果任务i卸载到卫星节点，产生任务i的IoT设备必须在卫星的visible_user列表中
        3. SatMECNode节点当前处理的任务大小（queue_backlog）不能超过节点的存储资源（buffer_capacity）
        
        Returns:
            mask: shape (action_space_size,), True表示有效动作，False表示无效动作
        """
        if self.world is None or len(self.current_task_pool) == 0:
            # 如果还没有初始化或没有任务，所有动作都视为有效
            return np.ones(self.action_space_size, dtype=bool)
        
        # 获取当前任务数量
        num_tasks = min(len(self.current_task_pool), self.I_max)
        
        # 预计算每个任务对每个目标的有效性
        # task_target_valid[i][target] = True 表示任务i可以卸载到目标target
        task_target_valid = np.ones((self.I_max, self.B), dtype=bool)
        
        for i in range(num_tasks):
            device, task = self.current_task_pool[i]
            task_cycles = task.total_cpu_cycles()
            
            # 检查每个可能的卸载目标
            for target in range(self.B):
                valid = True
                
                # target = 0: 本地执行（总是有效，假设本地设备有足够容量）
                if target == 0:
                    # 本地执行：检查设备本地队列+新任务是否会超过限制
                    # 注意：IoTDevice没有显式的存储限制，这里假设本地总是可以执行
                    # 如果需要限制本地存储，可以在这里添加检查
                    valid = True
                
                # target = 1..M: 卸载到卫星
                elif 1 <= target <= self.num_satellites:
                    sat_idx = target - 1
                    sat = self.world.satellites[sat_idx]
                    
                    if not isinstance(sat, SatMECNode):
                        valid = False
                    else:
                        # 约束2: 检查设备是否在卫星可见范围内
                        if device not in sat.visible_user:
                            valid = False
                        
                        # 约束3: 检查卫星存储资源是否足够
                        # 当前队列积压 + 新任务计算量 不能超过缓冲区容量
                        if sat.queue_backlog + task_cycles > sat.buffer_capacity:
                            valid = False
                
                # target = M+1: 卸载到云端（总是有效，假设云端容量无限）
                elif target == self.num_satellites + 1:
                    valid = True
                
                task_target_valid[i][target] = valid
        
        # 对于超出实际任务数的位置，所有目标都标记为有效（用0填充）
        for i in range(num_tasks, self.I_max):
            task_target_valid[i][:] = True
        
        # 生成完整的动作掩码
        # 遍历所有可能的动作（B^I_max种组合）
        action_mask = np.zeros(self.action_space_size, dtype=bool)
        
        for action in range(self.action_space_size):
            decisions = self.decode_action(action)
            valid = True
            
            # 检查这个动作对应的所有任务决策是否都有效
            for i in range(self.I_max):
                if not task_target_valid[i][decisions[i]]:
                    valid = False
                    break
            
            action_mask[action] = valid
        
        return action_mask
    
    
    def _get_info(self) -> dict:
        return {"current_step": self.current_step}

    # ======================== reset ========================

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.current_task_pool = []

        # 1. 创建物理世界时间
        start_time = Time(year=2025, month=1, day=1, hour=0, minute=0, second=0.0)

        # 2. 创建 Walker 星座与卫星
        walker = Walker(
            num_sats=self.num_satellites,
            h=550,
            angle=53.0,
            P_num=1,
            sat_tran_power=np.random.randint(200, 400, self.num_satellites),
            sat_tran_gain=np.random.randint(200, 400, self.num_satellites),
            sat_rec_gain=np.random.randint(200, 400, self.num_satellites),
            sat_comp_resource=np.random.randint(200, 400, self.num_satellites),
            sat_kappa_sat=np.random.randint(200, 400, self.num_satellites),
            sat_buffer_capacity=np.random.randint(200, 400, self.num_satellites),
        )
        satellites = walker.create_satellites()

        # 3. 创建世界对象并挂载卫星
        self.world = SatelliteWorld(walker, start_time)
        self.world.satellites = satellites

        # 4. 创建 IoT 设备
        self.world.user_clusters = []
        default_task = Task(size=1e6 * 8, cycles=800.0, max_delay=1.0)
        for uid in range(self.num_users):
            lon = float(np.random.uniform(-180, 180))
            lat = float(np.random.uniform(-60, 60))
            device = IoTDevice(
                id=uid,
                lon=lon,
                lat=lat,
                lambda0=self.lambda0,
                f_local=1e9,
                p_tx=1.0,
                kappa_ue=1e-27,
                default_task=default_task,
            )
            self.world.user_clusters.append(device)

        # 5. 创建云端服务器
        self.world.cloud_server = CloudServer(
            id=self.num_satellites + 1,
            lon=0.0,
            lat=0.0,
            f_cloud=1e9,
            p_tx=1.0,
            kappa_ue=1e-27,
        )

        # 6. 初始拓扑/可见性更新
        w = self.world
        w._update_link_states(w.current_time)
        w._update_visibility_matrix(w.current_time)

        # 7. 生成第一批任务，填充任务池，以便 agent 拿到初始观测
        self._generate_and_collect_tasks()

        observation = self._get_obs()
        info = self._get_info()
        return observation, info

    # ======================== step ========================

    def step(self, action):
        self.current_step += 1
        assert self.world is not None, "Call reset() first."
        w = self.world

        # ========== 1. 更新世界时间与轨迹 ==========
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

        # 更新 ISL 拓扑和用户-卫星可见性
        w._update_link_states(w.current_time)
        w._update_visibility_matrix(w.current_time)

        # ========== 2. 解码动作 ==========
        decisions = self.decode_action(action)
        # decisions[i] ∈ {0..B-1} 对应 current_task_pool[i] 的卸载目标

        # ========== 3. 对当前任务池中的每个任务执行卸载决策, 更新节点资源状态==
        total_delay = 0.0
        total_energy = 0.0
        overflow_count = 0
        num_tasks_decided = min(len(self.current_task_pool), self.I_max)

        for i in range(num_tasks_decided):
            device, task = self.current_task_pool[i]
            target = decisions[i]  # 0=本地, 1..M=卫星, M+1=云

            delay_i, energy_i, overflow_i = self._execute_offload(
                device, task, target, w
            )
            # TODO:奖励计算待修改
            total_delay += delay_i
            total_energy += energy_i
            if overflow_i:
                overflow_count += 1

        # ========== 4. 计算奖励 ==========
        reward = -(self.delay_weight * total_delay
                   + self.energy_weight * total_energy
                   + self.overflow_penalty * overflow_count)

        # ========== 5. 为下一时隙生成新任务并收集任务池 ==========
        self._generate_and_collect_tasks()

        # ========== 6. 终止条件 ==========
        terminated = self.current_step >= self.max_steps
        truncated = False

        observation = self._get_obs()
        info = self._get_info()
        info.update({
            "total_delay": float(total_delay),
            "total_energy": float(total_energy),
            "overflow_count": int(overflow_count),
            "num_tasks": num_tasks_decided,
        })

        return observation, reward, terminated, truncated, info

    # ======================== 内部辅助方法 ========================

    def _generate_and_collect_tasks(self):
        """
        让所有 IoT 设备生成新任务，然后从各设备队列中收集待决策任务，
        汇总到 self.current_task_pool（最多 I_max 个）。
        """
        assert self.world is not None
        # 所有设备产生新任务
        for device in self.world.user_clusters:
            device.generate_tasks(tau=self.world.dt)

        # 从各设备队列头部收集，总共最多 I_max 个
        self.current_task_pool = []
        for device in self.world.user_clusters:
            while device.task_queue and len(self.current_task_pool) < self.I_max:
                task = device.task_queue.pop(0)
                self.current_task_pool.append((device, task))
            if len(self.current_task_pool) >= self.I_max:
                break

    def _execute_offload(self, device: IoTDevice, task: Task,
                         target: int, w: SatelliteWorld
                         ) -> tuple[float, float, bool]:
        """
        执行单个任务的卸载决策，并更新设备/卫星节点资源占用。
        若目标节点资源不足，不执行卸载，返回 overflow=True 并计入惩罚。

        Args:
            device: 产生该任务的 IoT 设备
            task: 待卸载的任务
            target: 卸载目标
                0       → 本地执行
                1..M    → 卸载到卫星 (target-1)
                M+1     → 卸载到云端
            w: SatelliteWorld 引用

        Returns:
            (delay, energy, overflow_flag)
        """
        delay = 0.0
        energy = 0.0
        overflow = False

        M = self.num_satellites
        need_cycles = task.total_cpu_cycles()

        # ---------- 本地执行 ----------
        if target == 0:
            delay = w.compute_local_delay(device, task)
            energy = w.compute_local_energy(device, task)

        # ---------- 卸载到卫星 ----------
        elif 1 <= target <= M:
            sat_idx = target - 1
            sat = w.satellites[sat_idx]
            assert isinstance(sat, SatMECNode)

            # 绑定当前服务卫星
            device.current_sat = sat
            if device not in sat.service_users:
                sat.service_users.append(device)

            # 任务计算量入队
            arrival_cycles = task.total_cpu_cycles()
            overflow, _ = sat.update_queue(arrival_cycles, w.dt)

            # 计算延迟与能耗
            delay = w.compute_edge_delay(device, task, sat)
            energy = w.compute_edge_energy(device, task, sat)


        # ---------- 卸载到云端 ----------
        elif target == M + 1:
            if w.cloud_server is not None:
                delay = w.compute_cloud_total_delay(device, task, self.cloud)
                energy = w.compute_cloud_energy(device, task, self.cloud)
            else:
                print("云端未创建")

        return delay, energy, overflow

    # ======================== 渲染 / 关闭 ========================

    def render(self):
        if self.render_mode == "human":
            pool_info = [(d.id, t.task_size) for d, t in self.current_task_pool]
            print(f"[Step {self.current_step}] task_pool({len(self.current_task_pool)}): {pool_info}")
        elif self.render_mode == "rgb_array":
            return np.zeros((100, 100, 3), dtype=np.uint8)

    def close(self):
        pass
