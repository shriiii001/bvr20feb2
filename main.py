from jsb_gym.envs.BaseEnv import BVRBase
from jsb_gym.envs.config import baseEnv_conf

from stable_baselines3.common.env_util import make_vec_env
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import PPO
import os
import glob


class GymCallback(BaseCallback):
    def __init__(self, save_freq=200000):
        super().__init__()
        self.writer = SummaryWriter("runs/BVR_Evasive")
        self.save_freq = save_freq

    def _on_step(self):
        if self.num_timesteps % self.save_freq == 0:
            self.model.save(f"trained/BVR_Evasive_PPO_{self.num_timesteps}")
            print(f"Saved model at {self.num_timesteps} steps.")

        infos = self.locals.get("infos", [])
        for info in infos:
            if info.get("done"):
                self.writer.add_scalar("env/survival_time", info["trunk"], global_step=self.num_timesteps)
        return True


def main():
    print("Starting training for Evasive Maneuvering...")
    
    # Path to checkpoints
    checkpoint_dir = "trained"
    checkpoint_pattern = os.path.join(checkpoint_dir, "BVR_Evasive_PPO_*.zip")
    checkpoints = glob.glob(checkpoint_pattern)
    
    vec_env = make_vec_env(BVRBase, n_envs=4, vec_env_cls=SubprocVecEnv, env_kwargs={'conf': baseEnv_conf})        
    
    if checkpoints:
        # Find the latest checkpoint (max steps)
        latest_checkpoint = max(checkpoints, key=os.path.getctime)
        print(f"Resuming from checkpoint: {latest_checkpoint}")
        model = PPO.load(
            latest_checkpoint, 
            env=vec_env, 
            tensorboard_log="runs",
        )
    else:
        print("No checkpoint found. Starting from scratch.")
        # Advanced PPO hyperparameters for flight stability
        model = PPO(
            "MlpPolicy", 
            vec_env, 
            verbose=1, 
            tensorboard_log="runs",
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
        )
    
    total_timesteps = 5_000_000
    model.learn(total_timesteps=total_timesteps, callback=GymCallback())

    model.save("trained/BVR_Evasive_Final")
    print("Training complete. Model saved to trained/BVR_Evasive_Final")


if __name__ == "__main__":
    main()