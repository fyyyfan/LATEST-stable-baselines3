from gymnasium.envs.registration import register

register(
    id='SatelliteSingleAgentEnv-v0',
    entry_point='env.satellite_single_agent_env:SatelliteSingleAgentEnv',
    # max_episode_steps=...
)

