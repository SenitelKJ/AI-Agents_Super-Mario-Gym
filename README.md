# Super Mario Project - CITS3001

Sivakorn Juangbhanich (21312787) and Connor Harris (23208009)


## Setup

The Python Project was developed with  (`virtualenv`).
Refer to the `requirements.txt` file to install the required dependencies within the environment.  (`pip install -r requirements.t`)

System Information:
CPU: AMD Ryzen 5 3600, AMD Ryzen 5 5600 
GPU: NVIDIA GTX 3060ti & 4070.
Using CUDA +12.1
 (`pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`)

Dev & Test Environment: Python 3.11.4

##  1. Rule-Based Agent (RBA)

Run the RBA with the following command:
```
python rule_based_agent.py 
```
A Python process should begin running to demonstrate Mario attempting **'SuperMarioBros-1-1v0'**, with the bounding borders to highlight object detection, and performance metric overlayed.

Additional metrics (Total Reward, Score, Run, Level Completion) will appear in the Terminal.


## 2. Reinforcement-Learning Agent (RLA)

#### 1. Run the RLA with the following command to begin Training at default settings:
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

#### 2. Run the RLA with the following command to begin running (visualize) a existing model.

Begins running the Agent with the Trained model (no further training).
Additional outputs to Terminal provide debugging and performance statistics.
```
python rl_agent.py --vis [PATH_TO_MODEL] 
(e.g. WINDOWS: python rl_agent.py --vis models\\model_1000000.zip)
```
 Requires an existing models folder.
#### 3. Run the RLA with the following command to resume Training an existing model.

Resumes Training the model at the default settings.
```
python rl_agent.py --train [PATH_TO_MODEL] 
(e.g. WINDOW: python rl_agent.py --train models\model_1000000.zip)
```
  Requires an existing models folder.
  *Note: May overwrite existing Trained models within folder, if any.


## 3. Tensorboard Stats (RLA) 

Navigate to the "logs" directory, if created by the RLA, and open Terminal within the directory.
Run the following command and navigate to the served localhost to view RLA's neural network statistics.
```
tensorboard --logdir=.
```