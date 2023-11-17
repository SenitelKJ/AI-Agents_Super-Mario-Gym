import gym
import os
import numpy as np
import cv2
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, RIGHT_ONLY
from gym.wrappers.gray_scale_observation import GrayScaleObservation
from nes_py.wrappers import JoypadSpace
from sys import argv

# RL AGENT
from stable_baselines3 import PPO, DQN
from stable_baselines3.common.vec_env import VecFrameStack, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env

def rl_agent():

    # Callback Function for Stats.
    class TrainAndLoggingCallback(BaseCallback):
        def __init__(self, check_freq, save_path, verbose=1):
            super(TrainAndLoggingCallback, self).__init__(verbose)
            self.check_freq = check_freq
            self.save_path = save_path
            self.episode_rewards = []

        def _init_callback(self):
            if self.save_path is not None:
                os.makedirs(self.save_path, exist_ok=True)

        def _on_step(self):
            self.episode_rewards.append(np.mean(self.locals["rewards"]))
            # print("Logging Reward:", np.mean(self.episode_rewards))

           # Check if an episode is done
            if ('terminated' in self.locals and np.any(self.locals['terminated'])) or ('truncated' in self.locals and np.any(self.locals['truncated']))  :
                # Log the average reward of the episode
                self.logger.record("train/episode_reward", np.mean(self.episode_rewards))
                self.episode_rewards = []
                print(rewards)

            if self.n_calls % self.check_freq == 0:
                model_path = os.path.join(self.save_path, f"model_{self.n_calls}")
                self.model.save(model_path)

            return True
        
    # Custom Wrapper: To Perform Frame Skipping. Agent makes a decision every _skip frames.
    # Speeds up simulation and training. Rewards are aggregated, so the agent still receives the total reward.
    class SkipFrame(gym.Wrapper):
        def __init__(self, env, skip):
            super().__init__(env)
            self._skip = skip

        def step(self, action):
            total_reward = 0.0
            done = False
            for _ in range(self._skip):
                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                total_reward += reward
                if done:
                    break
            return obs, total_reward, terminated, truncated, info
        
    # Custom Wrapper: Rolling Rewards to encourage Agent to make it to latter parts of the level.
    class CustomReward(gym.Wrapper):
        def __init__(self, env=None): 
            super(CustomReward, self).__init__(env)
            self.reward_mapping = {
                1000: 5,
                2000: 10,
                3000: 15
            }

        def reset(self, **kwargs):
            return self.env.reset(**kwargs)
        
        def step(self, action):
            state, reward, terminated, truncated, info = self.env.step(action)

            # Big Reward for Getting The Flag - Clipped to +15?
            if info.get("flag_get", False): 
                reward += 15
                print(f"Flag Reward Get! +15")
                print(reward)

            if info.get("x_pos", None) in self.reward_mapping:
                reward += self.reward_mapping[info["x_pos"]]
                print(f"Reward Get! +{self.reward_mapping[info['x_pos']]}")
                print(reward)
                
            return state, reward, terminated, truncated, info
        
    # Resize Observed Space toFor "efficiency" - May Impact Agent Performance.
    class CustomResize(gym.ObservationWrapper):
        def __init__(self, env, size):
            gym.ObservationWrapper.__init__(self, env)
            (oldh, oldw, oldc) = env.observation_space.shape
            newshape = (size, size, oldc)
            self.observation_space = gym.spaces.Box(low=0, high=255,
                shape=newshape, dtype=np.uint8)

        def observation(self, frame):
            height, width, _ = self.observation_space.shape
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            if frame.ndim == 2:
                frame = frame[:,:,None]
            return frame

    # -----------------------------------------------------------------------------------
    # Setup environment
    env = gym.make('SuperMarioBros-1-1-v0', apply_api_compatibility=True, render_mode="human")
    env = JoypadSpace(env, RIGHT_ONLY)

    # Fix for Version descrepancy in gym. REF: https://stackoverflow.com/questions/76509663/typeerror-joypadspace-reset-got-an-unexpected-keyword-argument-seed-when-i
    JoypadSpace.reset = lambda self, **kwargs: self.env.reset(**kwargs)
    env = Monitor(env, "./monitor/")

    # PREPROCESSING (Wrap with Grayscaling/Inside Dummy Env): 
    env = CustomReward(env)
    env = SkipFrame(env, skip=4)
    env = GrayScaleObservation(env, keep_dim=True)
    env = CustomResize(env, size=84)
    env = DummyVecEnv([lambda: env]) 
    env = VecFrameStack(env, 4, channels_order="last")


    # ----------------------------------------------------------------------------------------------------------

    # Hyperparameters (REF: Stablebaselines, 2023: https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html )

    # "Callback for saving a model, done every check_freq steps." - Default: check_freq=100000
    check_freq=100000  
    
    # "The total number of samples to train on." - Default: total_timesteps=1000000
    total_timesteps=1000000   

    # Policy learning rate (PPO) - Default: learning_rate=0.00001
    learning_rate=0.00003 


    # EXECUTE FROM CLI: NO MODEL
    if len(argv) == 1:

        # Create Model and logger:Save the Model at X Freq.
        logger = TrainAndLoggingCallback(check_freq=check_freq, save_path="models")
        # AI Model (PPO): ADJUST for Learning_rate for experimentation (Default learning_rate=0.000001)
        model = PPO("CnnPolicy", env, verbose=1, learning_rate=learning_rate, n_steps=512, ent_coef=0.01, tensorboard_log="logs") # Entropy Bonus: ent_coef=0.01
        # Train the AI Model: Terminates at X Steps.
        model.learn(total_timesteps=total_timesteps, callback=logger)


    # EXECUTE FROM CLI: WITH MODEL, TO VISUALIZE ("python rl_agent.py --vis models\model_100000.zip") 
    elif len(argv) == 3 and argv[1] == "--vis":
        model = PPO.load(argv[2])
        state = env.reset()

        # Custom Evalaution Metrics
        total_reward = 0
        all_rewards = []
        episode_count = 0
        success = 0
        score_array = []

        # Evaluate Model over X0 Episodes with Metrics.
        while episode_count < 100:
            action, _ = model.predict(state)
            state, rewards, done, info = env.step(action)

            total_reward += rewards
            level_completed = info[0]['flag_get']

            env.render()

            # Check if Level has been Completed.
            if level_completed:
                print("LEVEL COMPLETED.")
                episode_count += 1
                all_rewards.append(total_reward)
                mean_reward = float(sum(all_rewards) / episode_count if episode_count > 0 else 0)
                print("Total Reward:", total_reward, "Mean Total Reward:", round(mean_reward,2),"Episodes:", episode_count) 
                state = env.reset()
                total_reward = 0
                success += 1

                score = info[0]["score"]
                score_array.append(score)
                print("Iteration Score:",score)


             # If Mario dies or any other episode termination condition is met
            if done and not level_completed:
                episode_count += 1
                all_rewards.append(total_reward)
                mean_reward = float(sum(all_rewards) / episode_count if episode_count > 0 else 0)
                print("Total Reward:", total_reward, "Mean Total Reward:", round(mean_reward,2),"Episodes:", episode_count)
                state = env.reset()  # Reset the state after resetting the environment
                total_reward = 0     # Reset the total_reward for a new episode

                score = info[0]["score"]
                score_array.append(score)
                print("Iteration Score:",score)


        # Compute and print the success rate after exiting the while loop.
        success_rate = success / episode_count * 100  # Convert to percentage
        print(f"Success Rate: {success_rate:.2f}%")
        print(f"Average Score: {np.mean(score_array)}")


    # EXECUTE FROM CLI: WITH MODEL, TO TRAIN ("python rl_agent.py --train models\model_100000.zip")
    # (Doesn't retain output data: "iterations, time_elasped, total_timesteps.. yet)"
    elif len(argv) == 3 and argv[1] == "--train":
        model = PPO.load(argv[2], env=env)
        print(argv[2])
        print(model)

        # Continue Training
        logger = TrainAndLoggingCallback(check_freq=check_freq, save_path="models")
        model.learn(total_timesteps=total_timesteps, callback=logger)

    else:
        print("rl_agent: Invalid arguments provided. Takes either 0 or 1 argument (model)")
        print("rl_agent: python rl_agent [model]")


def main():

    # EXECUTE RL_AGENT (Takes Args)
    rl_agent()

if __name__ == "__main__":
    main()

