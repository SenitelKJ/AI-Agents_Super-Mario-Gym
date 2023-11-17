from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import gym
import numpy as np
import cv2

# Testing Params for Debugging & Stats.
success = 0
score = 0
total_reward_array = []
score_array = []


# Execute Rule-Based - Make this optional executable from CMD LINE Later.
# Load Sprite Templates for Object Detection.
def load_sprites():
    goomba_1 = cv2.imread('sprites\goomba_1.png', 0)
    goomba_2 = cv2.imread('sprites\goomba_2.png', 0)
    mario_1 = cv2.imread('sprites\mario_1.png', 0)
    mario_2 = cv2.imread('sprites\mario_2.png', 0)
    mario_3 = cv2.imread('sprites\mario_3.png', 0)
    mario_4 = cv2.imread('sprites\mario_4.png', 0)
    mario_5 = cv2.imread('sprites\mario_5.png', 0)
    mario_6 = cv2.imread('sprites\mario_6.png', 0)
    mario_7 = cv2.imread('sprites\mario_7.png', 0)
    block_4 = cv2.imread('sprites\\block4.png', 0)
    pipe_upper = cv2.imread('sprites\pipe_upper_section.png', 0)
    pipe_lower = cv2.imread('sprites\pipe_lower_section.png', 0)
    koopa_a = cv2.imread('sprites\koopaA.png', 0)
    koopa_a = cv2.flip(koopa_a, 1)  # Flip horizontally
    koopa_b = cv2.imread('sprites\koopaB.png', 0)
    koopa_b = cv2.flip(koopa_b, 1)  # Flip horizontally
    floor_block_main = cv2.imread('sprites\\block2.png', 0)

    red = (0,0,255)
    blue = (255,0,0)
    green = (0,255,0)
    enemy_sprite_list = [(goomba_1, 0.5,  goomba_1.shape[0], goomba_1.shape[1], red, 'Goomba' ),
                         (koopa_a, 0.5,  koopa_a.shape[0], koopa_a.shape[1], red, 'Koopa' ),
                         (koopa_b, 0.5,  koopa_b.shape[0], koopa_b.shape[1], red, 'Koopa' )]
    mario_sprite_list = [(mario_1, .65,  mario_1.shape[0], mario_1.shape[1], green, 'Running' ),
                         (mario_2, .65,  mario_2.shape[0], mario_2.shape[1], green, 'Running'),
                         (mario_3, .65,  mario_3.shape[0], mario_3.shape[1], green, 'Running'),
                         (mario_6, .65,  mario_6.shape[0], mario_6.shape[1], green, 'Jumping!'),
                         (mario_7, .65,  mario_7.shape[0], mario_7.shape[1], green, 'Idle')]
    world_sprite_list = [(block_4, 0.60, block_4.shape[0], block_4.shape[1], blue, '')] #Left blank for the frame text
    pipe_list =  [(pipe_upper, .90,  pipe_upper.shape[0],  pipe_upper.shape[1], blue, 'upper-pipe' )]
    world_blocks_list = [(floor_block_main, 0.6,  floor_block_main.shape[0], floor_block_main.shape[1], blue, '' )]

    return enemy_sprite_list, mario_sprite_list, world_sprite_list, pipe_list, world_blocks_list

class detect(object):
	
    def __init__(self, frame_size):
        self.frame_size = frame_size
        self.x_scale = frame_size[1] / 256
        self.y_scale = frame_size[0] / 240
        self.prev_player_x = None
        self.prev_player_y = None
        self.stationary_counter = 0  # Counter to keep track of stationary frames
        self.largest_distance = ((0 - frame_size[1]) ** 2 + (0 - frame_size[0]) ** 2) ** 0.5
        self.largest_distance_pipe = ((0 - frame_size[1]) ** 2 + (0 - frame_size[0]) ** 2) ** 0.5

    # SUPPORT FUNCTION:
    def is_mario_stationary(self, player_x, player_y):
        # If previous positions are not set, initialize them
        if self.prev_player_x is None or self.prev_player_y is None:
            self.prev_player_x = player_x
            self.prev_player_y = player_y
            return False

        # Check if Mario's position has changed in either x or y direction
        if player_x == self.prev_player_x and player_y == self.prev_player_y:
            self.stationary_counter += 1
        else:
            self.stationary_counter = 0

        # Update previous positions
        self.prev_player_x = player_x
        self.prev_player_y = player_y

        # Define a threshold for consecutive stationary frames (e.g., 10 frames)
        stationary_frame_threshold = 10

        # Return True if Mario has been stationary for a certain number of frames
        return self.stationary_counter >= stationary_frame_threshold
    

    # OBJECT DETECTION:
    def detect(self, frame, frame_grey, sprite_list):
        pt_list = []
        for sprite in sprite_list:
            res = cv2.matchTemplate(frame_grey, sprite[0], cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= sprite[1])
            for pt in zip(*loc[::-1]):
                cv2.rectangle(frame, pt, (pt[0] + sprite[3], pt[1] + sprite[2]), sprite[4], 2)
                if len(sprite) == 6:
                    cv2.putText(frame, sprite[5], (pt[0], pt[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, sprite[4], 1, cv2.LINE_AA)
                pt_list.append(pt)
        return frame, pt_list
    
    # OBJECT DETECTION: MARIO
    def detect_mario(self, frame, frame_grey, sprite_list):
        pt_list = []
        for sprite in sprite_list:

            sprite_image = sprite[0]
            # Get the height and width of the image
            height, width = sprite_image.shape

            # Crop 2 pixels from each edge. (NARROW DETECTION)
            cropped_sprite = sprite_image[2:height-2, 2:width-2]

            res = cv2.matchTemplate(frame_grey, cropped_sprite, cv2.TM_CCOEFF_NORMED)
            loc = np.where(res >= sprite[1])
            for pt in zip(*loc[::-1]):
                pt = (pt[0] - 4, pt[1] - 1)
                cv2.rectangle(frame, pt, (pt[0] + 14, pt[1] + 16), sprite[4], 2)
                if len(sprite) == 6:
                    cv2.putText(frame, sprite[5], (pt[0], pt[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, sprite[4], 1, cv2.LINE_AA)
                pt_list.append(pt)
        return frame, pt_list
    
    # DISTANCE (MARIO TO TARGET) CALCULATION.
    def get_x_distance(self, mario_loc, target_location):

        # print("Target Location: ", target_location)
        # print("Mario Location: ", mario_loc)

        if len(mario_loc) == 0:
            return 9999, 0
        else: 
            mario_location = mario_loc[0]
            mario_x =  mario_loc[0][0]
            closest_target = 9999            

            if len(target_location) > 0:
                for i in target_location:
                    target_x_position = i[0]
                    target_distance = (target_x_position - mario_x)      
                    if target_distance < closest_target and target_distance > 0:
                        closest_target = target_distance
            return closest_target, mario_location

def rule_based_agent():

    # START OF RULE-BASED. (Refactor out of Main?)
    env = gym.make('SuperMarioBros-1-1-v0', apply_api_compatibility=True)
    
    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    enemy_sprites, mario_sprites, world_sprites, pipe_sprites, floor_sprites = load_sprites()
    total_reward = 0
    done = False
    env.reset()

    observation_space = env.observation_space.shape

    # Create Observation Space
    detection = detect(observation_space)
    action = env.action_space.sample()

    # Track if Mario can Jump.
    reset_jump_timer = 0

    #Save last location to check if Mario is stuck.
    prev_mario_y = 0
    boost_count = 0
    steps = 0

    global success
    global total_reward_array
    global death_count
    global score

    while not done:
        
        # Debugging:
        # print(action)
        obs, reward, terminated, truncated, info = env.step(action)
        frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
        frame_grey = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)

        player_x = info['x_pos'] # Starts at 40
        player_y = info['y_pos'] # Starts at 79
        

        # METRICS TO FRAME.
        frame = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
        font = cv2.QT_FONT_NORMAL
        frame = cv2.putText(frame, 'X: ' + str(player_x), (10, 50), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        frame = cv2.putText(frame, 'Y: ' + str(player_y), (10, 70), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        frame, mario_loc = detection.detect_mario(frame, frame_grey, mario_sprites)
        frame, enemy_loc = detection.detect(frame, frame_grey, enemy_sprites)
        frame = cv2.putText(frame, 'Enemies: ' + str(len(enemy_loc)), (10, 90), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA) 

        # Frame the secondary block type (shows up later in stage 1)
        frame, block4_loc = detection.detect(frame, frame_grey, world_sprites)
        
        # Frame the pipes
        frame, pipe_loc = detection.detect(frame, frame_grey, pipe_sprites)

        # Frame the floor
        frame, floor_location = detection.detect(frame, frame_grey, floor_sprites)
        
        # Support Function to Check if Mario is Stationary.
        is_stationary = detection.is_mario_stationary(player_x, player_y)

        # Object Detection: Get Target Distances
        closest_enemy, mario_location = detection.get_x_distance(mario_loc, enemy_loc)
        closest_pipe, mario_location = detection.get_x_distance(mario_loc, pipe_loc)
        closest_block4, mario_location = detection.get_x_distance(mario_loc, block4_loc)

        # Boolean for block4 distance
        is_closest_block = closest_block4 < 25

        # Boolean for other stuff
        floor_1, floor_2, floor_3 = floor_location[9][0], floor_location[8][0], floor_location[7][0]
        floor_gap = (floor_1 and floor_2 and floor_3) is not None and ((floor_1 - floor_2) > 16) or ((floor_2 - floor_3) > 16)

        reset_jump_timer -= 1    

        if player_x == 2210:
            action = 2   
            print("DEBUG: JUMP!")

        if closest_pipe < 25 and reset_jump_timer > 0:
            # print("Pipe Distance: ", closest_pipe)
            action = 2
            steps += 1
            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        elif is_closest_block and player_y >= 143 and boost_count < 5 and prev_mario_y == 143:
            # print("Boosting") # Debugging
            action = 4
            steps += 1
            frame = cv2.putText(frame, 'Key Pressed: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            reset_jump_timer = 0 
            boost_count += 1
        
        elif is_closest_block and player_y == 143 and boost_count >= 5 and player_x > 2415:
            # print("Boosting part 2") # Debugging
            steps += 1
            action = 3
            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            boost_count += 1
            if boost_count >= 8:
                # print("Major boost alert") # Debugging
                action = 4
                frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
                boost_count = 0

        elif is_closest_block and (player_y < 130 or player_y > 170) and reset_jump_timer > 0:
            # print("Jumping") # Debugging
            action = 4
            if player_x == 2226:
                # print("STUCK: GAP") # LOW PRIORITY DEBUG - RE-CREATABLE? 
                action = 2
                reset_jump_timer = 0 

            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        elif  closest_enemy < 38 and reset_jump_timer > 0 and player_y < 120: 
            # print("Enemy Distance: ", closest_enemy) # Debugging
            steps += 1
            action = 2
            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        
        # Detect gap in the floor.
        elif floor_gap:
            # print("Gap discovered!") # Debugging
            action = 4 
            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        # Check if Mario is Stationary.
        elif is_stationary:
            # print("Stationary detected!") # Debugging
            action = 6
            if player_y == 159: # Final Mountain
                # print("STUCK: FINAL MOUNTAIN") # Debugging
                action = 5
            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        else: 
            #print("Running")
            action = 3
            frame = cv2.putText(frame, 'Key: ' + str(action), (10, 110), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            steps += 1
            if not player_x == 2226:
                reset_jump_timer = 20
        
        # Successful changes (lack consistency:)
        #    default action is sprint
        #    mario jump over enemy has a limit, and enemy distance is reduced
        #    

        # STATS: Shows closest Enemy / Pipe DIstance.
        if closest_enemy == 9999:
            frame = cv2.putText(frame, 'Closest E: -', (10, 130), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        else: 
            frame = cv2.putText(frame, 'Closest E: {}'.format(round(closest_enemy,2)), (10, 130), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)

        if closest_pipe == 9999:
            frame = cv2.putText(frame, 'Closest P: -', (10, 150), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        else:
            frame = cv2.putText(frame, 'Closest P: {}'.format(round(closest_pipe,2)), (10, 150), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)


        frame = cv2.putText(frame, 'Total Reward: {}'.format(round(total_reward,2)), (115, 50), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        frame = cv2.putText(frame, 'Total Steps: ' + str(steps), (115, 70), font, 0.4, (0, 0, 0), 1, cv2.LINE_AA)


        # # actions for very simple movement
        # SIMPLE_MOVEMENT = [
        #  0   ['NOOP'], 
        #  1   ['right'],
        #  2   ['right', 'A'],
        #  3   ['right', 'B'],
        #  4   ['right', 'A', 'B'],
        #  5   ['A'],
        #  6   ['left'],
        # ]

        prev_mario_x = player_x
        prev_mario_y = player_y

        # Rendering
        cv2.imshow("Mario [Rule-based]", frame)

        if cv2.waitKey(1)&0xFF == ord('q'):
            break

        level_completed = info['flag_get']


        # Check if Level has been Completed.
        if level_completed:
            total_reward += reward
            print("LEVEL COMPLETED.")
            success += 1
            score = info["score"]
            done = terminated or truncated
            break
        else:
            total_reward += reward
            score = info["score"]
            done = terminated or truncated

            
    print("Total Reward:", total_reward)
    print("Score:", score)
    total_reward_array.append(total_reward)
    score_array.append(score)


    if done:
        env.reset()

def main():

    runtime = 50
    run = 0

    # Execute Rule-Based - Make this optional executable from CMD LINE Later.
    print("---------Running Rule-Based Agent---------")
    print("Runtime:", runtime)
    
    for _ in range(runtime):
        rule_based_agent()
        run += 1
        print("Run:", run)

    print("---------Finished Testing Rule-Based Agent---------")
    print("Successes:", success)
    print("Success Rate:", (success/runtime)*100)
    print("Mean Reward:", np.mean(total_reward_array))
    print("Mean Score:", np.mean(score_array))



if __name__ == "__main__":
    main()

