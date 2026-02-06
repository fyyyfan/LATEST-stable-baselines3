import gymnasium as gym
from stable_baselines3 import DQN

def main():
    # 创建环境 (SB3 使用 gymnasium)
    env = gym.make("CartPole-v1")

    # 初始化模型 - 注意 SB3 更加自动化
    model = DQN(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-3,
        tensorboard_log="./dqn_cartpole_logs/"
    )

    print("开始训练...")
    # 默认 verbose=1 会自动打印训练表格
    model.learn(total_timesteps=100000, tb_log_name="cartpole_run_0119")

    model.save("sb3_cartpole_model")
    print("训练完成并保存。")

if __name__ == "__main__":
    main()