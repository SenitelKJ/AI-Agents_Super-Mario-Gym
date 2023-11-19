
# Playing Super Mario Bros. with Rule-based & Reinforcement Learning Agents (AI)

## Overview

This Project seeks to compare the performance of a simple hand-implemented Rule-based Agent (“RBA”), against a Reinforcement-Learning Agent (“RLA”) utilizing [Stable Baseline3’s](https://github.com/DLR-RM/stable-baselines3) PPO Algorithm, and CNN Policy, in addition to Stable Baseline3’s host of additional libraries for preprocessing and performance analysis.

This Project is based upon Christian Kauten's `gym-super-mario-bros`, an "[OpenAI Gym](https://github.com/openai/gym) environment for Super Mario Bros. & Super Mario Bros. 2 (Lost Levels) on The Nintendo Entertainment System (NES) using [the nes-py emulator](https://github.com/Kautenja/nes-py)".

&nbsp;

****Rule-Based Agent (RBA)****
An RBA operates based on a predefined set of rules. Our approach to constructing the RBA was rooted in object detection. The primary goal was to recognize game elements such as enemies, pipes, blocks, floor gaps, and Mario himself, then make decisions based on their relative positions and characteristics. Objective detection was achieved by importing and reading object sprites with OpenCV, performing template matching, and calculating pixel distance within the observed space. We also supplemented decision-making, based on Mario’s x and y position within the world.

![MARIO-RBA](https://github.com/SenitelKJ/gym-super-mario-bros-overview/assets/24694609/45baf567-1fae-4b77-8629-2dbecf0f1237)


****Reinforcement Learning Agent (RLA)****
 In contrast to the RBA which followed hardcoded strategies based on object detection, our Reinforcement Learning Agent (RLA) was designed to adaptively learn optimal strategies through trial and error. We leveraged the Proximal Policy Optimization (PPO) algorithm, a popular reinforcement learning approach, courtesy of Stable Baselines3. The simplicity, and light resource consumption of PPO was preferred over DQN (briefly tested - and proved memory hungry due to buffer sizes). Moreover, we chose a convolutional neural network (CNN) policy, as it's ideally suited for image-based inputs such as the Super Mario game frames.

 ![MARIO-RLA](https://github.com/SenitelKJ/gym-super-mario-bros-overview/assets/24694609/fedcc4d7-8dc5-403f-b57d-266fb668f807)


&nbsp;

****Summary of Performances****
The RBA performs well for 'SuperMarioBros-v0'. This is expected, due to its specialized nature of object detection and level-specific decision making: After basic object detection was implemented, if Mario became “stuck” at a given x or y position, the RBA was given specific instructions (based on respective x or y positions) to execute certain actions to free himself.

Despite the slight variance of each level, and occasionally getting stuck, the deterministic nature of the RBA successfully and consistently completed the first stage: Over 100 iterations, the RBA demonstrated a 90% success rate of completion, and a mean reward value of 3000, utilizing the default reward function of 'gym_super_mario_bros'.

Conversely the RBA immediately fails to perform on any other stages due to the introduction of new objects (enemies and obstacles), and a lack of hardcoded level-specific guidance. Furthermore, The RBA scored a meager mean reward of 135 for 'SuperMarioBros-1-2-v0' and 249 for 'SuperMarioBros-1-1-v1', a decrease of 94% and 90% respectively against the mean reward of 2520 of 'SuperMarioBros-1-1-v0', over 50 non-training Iterations. In-game 'Score' reduced from a mean of 426 to 0 in both tests (-100%). Therefore, we conclude the RBA’s transfer learning ability, and performance on unseen levels, is essentially non-existent.

![MARIO-RBA-2](https://github.com/SenitelKJ/gym-super-mario-bros-overview/assets/24694609/17c7fe04-2388-4c17-89af-eb7ed58ab56e)


The RLA training was extensively tested with various preprocessing methods, hyperparameters and training length, but struggled to produce consistent and successful results until the RLA training model reached approximately ~8M (million) step intervals. Despite demonstrating occasional regression in performance, testing the trained model over 100 iterations shows a success rate of ~70%. Furthermore, the RLA achieved higher mean rewards on other stages, thus demonstrating it's superior ability for transfer learning, compared to the RBA.

![MARIO-RLA-2](https://github.com/SenitelKJ/gym-super-mario-bros-overview/assets/24694609/7e2e024f-f3c9-4637-a65e-e4bb4fb76640)

Various Training Methods & Hyperparameter adjustments for the RLA are listed below:
```
1. Training at different 'Learning_rate' + sequential training at different rates (e.g. 1M at
0.00001, then at 0.00001)
2. Training at various 'Total_timesteps' lengths: 100K, 500K, 1M, 5M Steps.
3. Training with Entropy Bonus ('ent_coef=0.01' ) to mitigate local optima problems.
4. Training with and without 'gamma' and 'gae_lambda' adjustments.
5. Training with different Action Spaces ('RIGHT_ONLY' vs 'SIMPLE_MOVEMENT').
6. Training with and without Framing Skipping.
7. Training with Custom Reward Wrapper (e.g. Rolling Rewards + Bonus for Touching Flag)
8. Training with and without Observed Space Resizing.
9. Training on SuperMarioBros-v3, then on SuperMarioBros-v0.
10. Training on SuperMarioBros-1-1-v0, then on another stage.
11. Training with 'MlpPolicy' instead of 'CnnPolicy'.
12. Training with DQN briefly instead. 
```

&nbsp;

## Setup

The Python Project was developed with  (`virtualenv`).
Refer to the `requirements.txt` file to install the required dependencies within the environment.  (`pip install -r requirements.t`)

****System Information****
CPU: AMD Ryzen 5 3600, AMD Ryzen 5 5600 
GPU: NVIDIA GTX 3060ti & 4070.
Using CUDA +12.1
 (`pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`)
Dev & Test Environment: Python 3.11.4

&nbsp;

###  1. Rule-Based Agent (RBA)

Run the RBA with the following command:
```
python rule_based_agent.py 
```
A Python process should begin running to demonstrate Mario attempting **'SuperMarioBros-1-1v0'**, with the bounding borders to highlight object detection, and performance metric overlayed.

Additional metrics (Total Reward, Score, Run, Level Completion) will appear in the Terminal.

&nbsp;
### 2. Reinforcement-Learning Agent (RLA)

#### 2.1 Run the RLA with the following command to begin Training at default settings:
```
python python rl_agent.py 
```
A Python process should begin training an RLA attempting **'SuperMarioBros-1-1v0'**, with frame-skipping.
Additional training metrics per n_steps (512) should be outputted to the terminal for additional insight.

Also creates a "models", "logs" and "monitor, folder to store Tensorboard Logs, models, and stats in the current directory.
```
Default Settings:
total_timesteps=1000000
learning_rate=0.00003
Policy: PPO("CnnPolicy")
```

#### 2.2 Run the RLA with the following command to begin running (visualize) a existing model.

Begins running the Agent with the Trained model (no further training).
Additional outputs to Terminal provide debugging and performance statistics.
```
python rl_agent.py --vis [PATH_TO_MODEL] 
(e.g. WINDOWS: python rl_agent.py --vis models\\model_1000000.zip)
```
 Requires an existing models folder.
#### 2.3 Run the RLA with the following command to resume Training an existing model.

Resumes Training the model at the default settings.
```
python rl_agent.py --train [PATH_TO_MODEL] 
(e.g. WINDOW: python rl_agent.py --train models\model_1000000.zip)
```
  Requires an existing models folder.
  *Note: May overwrite existing Trained models within folder, if any.

&nbsp;

## Tensorboard Stats (RLA) 

After executing the RLA, a "logs" directory should be created, if one does not already exist. Open Terminal within the directory and run the following command. A link will be provided to navigate to the served localhost to review the RLA's neural network statistics.
```
tensorboard --logdir=.
```
