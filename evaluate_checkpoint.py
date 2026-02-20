from jsb_gym.envs.BaseEnv import BVRBase
from jsb_gym.envs.config import baseEnv_conf
from stable_baselines3 import PPO
import os

# CONFIGURATION
MODEL_PATH = "trained/BVR_Evasive_PPO_2400000.zip" # Change to latest checkpoint
EPISODES = 1

def evaluate():
    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}")
        return

    print(f"Loading model for evaluation: {MODEL_PATH}")
    env = BVRBase(baseEnv_conf)
    model = PPO.load(MODEL_PATH)
    
    for i in range(EPISODES):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            env.log_tacview() # Log to data_output/tacview
            total_reward += reward
        
        print(f"Episode {i+1} complete. Total Reward: {total_reward}")
    
    # Force save of Tacview logs if not handled by env.done
    env.done = True
    env.log_tacview()
    
    print("Evaluation finished. View data in Tacview from data_output/tacview/")

if __name__ == "__main__":
    evaluate()
