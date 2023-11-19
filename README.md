# Playing Super Mario Bros. with Rule-based & Reinforcement Learning Agents (AI)

## Overview

This Project seeks to compare the performance of a simple hand-implemented Rule-based Agent (“RBA”), against a Reinforcement-Learning Agent (“RLA”) utilizing [Stable Baseline3’s](https://github.com/DLR-RM/stable-baselines3) PPO Algorithm, and CNN Policy, in addition to Stable Baseline3’s host of additional libraries for preprocessing and performance analysis.

This Project is based upon Christian Kauten's `gym-super-mario-bros`, an "[OpenAI Gym](https://github.com/openai/gym) environment for Super Mario Bros. & Super Mario Bros. 2 (Lost Levels) on The Nintendo Entertainment System (NES) using [the nes-py emulator](https://github.com/Kautenja/nes-py)".

&nbsp;

****Rule-Based Agent (RBA)****
An RBA operates based on a predefined set of rules. Our approach to constructing the RBA was rooted in object detection. The primary goal was to recognize game elements such as enemies, pipes, blocks, floor gaps, and Mario himself, then make decisions based on their relative positions and characteristics. Objective detection was achieved by importing and reading object sprites with OpenCV, performing template matching, and calculating pixel distance within the observed space. We also supplemented decision-making, based on Mario’s x and y position within the world.


****Reinforcement Learning Agent (RLA)****
 In contrast to the RBA which followed hardcoded strategies based on object detection, our Reinforcement Learning Agent (RLA) was designed to adaptively learn optimal strategies through trial and error. We leveraged the Proximal Policy Optimization (PPO) algorithm, a popular reinforcement learning approach, courtesy of Stable Baselines3. The simplicity, and light resource consumption of PPO was preferred over DQN (briefly tested - and proved memory hungry due to buffer sizes). Moreover, we chose a convolutional neural network (CNN) policy, as it's ideally suited for image-based inputs such as the Super Mario game frames.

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
