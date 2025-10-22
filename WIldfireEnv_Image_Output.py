import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.signal import convolve2d
from utils.map_generator import class_array_to_image

LABELS = {"water": 0, "forest": 1, "structure": 2, "fire": 3, "burnt": 4}


class WildfireEnv(gym.Env):
    def __init__(
        self,
        map,
        num_ticks_per_action=10,
        water_radius=5,
        p_spontanious_combustion=0.000001,
        p_spread=0.01,
        p_burn_out=0.003,
        save_frames=False,
        fire_punishment=10,
        forest_reward=1,
        structure_reward=5,
        episode_length=10000,
    ):

        # can observe the map of given shape with 5 possible pixel values
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(map.shape[0], map.shape[1], 3),
            dtype=np.uint8
        )

        # can act by providing an [x,y] tuple within these dimensions
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)

        # store the original map so we can reset to it for each episode
        self.original_map = map.copy()

        # set the current state to the map
        self.state = map.copy()

        self.num_ticks_per_action = num_ticks_per_action
        self.water_radius = water_radius
        self.p_spontaneous_combustion = p_spontanious_combustion
        self.p_spread = p_spread
        self.p_burn_out = p_burn_out
        self.save_frames = save_frames
        self.frames = []

        self.fire_punishment = fire_punishment
        self.forest_reward = forest_reward
        self.structure_reward = structure_reward

        self.step_count = 0
        self.episode_length = episode_length

        self.cumulative_reward = 0

        self.fire_out_step_count=0

    def reset(self, seed=None, options=None):
        self.step_count = 0
        super().reset(seed=seed)
        self.state = self.original_map.copy()
        # print(f"Output_shape {class_array_to_image(self.state)}")
        self.fire_out_step_count=0
        self.frames = []
        self.cumulative_reward=0
        self.run_simulation(num_frames=100)
        return np.array(class_array_to_image(self.state)), {}

    def run_simulation(self, num_frames):
        kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])

        for i in range(num_frames):
            new_map = self.state.copy()

            # 1️⃣ Spontaneous combustion (plants only)
            plant_mask = new_map == 1
            new_map[
                plant_mask
                & (np.random.rand(*new_map.shape) < self.p_spontaneous_combustion)
            ] = 3  # fire

            # 2️⃣ Fire spreading
            fire_mask = (new_map == 3).astype(int)
            neighbor_fire_count = convolve2d(
                fire_mask, kernel, mode="same", boundary="fill", fillvalue=0
            )

            # Probability that a cell catches fire from neighbors
            spread_prob = 1 - (1 - self.p_spread) ** neighbor_fire_count
            spread_random = np.random.rand(*new_map.shape)

            # Only plants or humans can catch fire
            spread_cells = ((new_map == 1) | (new_map == 2)) & (
                spread_random < spread_prob
            )
            new_map[spread_cells] = 3

            # 3️⃣ Burn out fires
            fire_cells = new_map == 3
            new_map[fire_cells & (np.random.rand(*new_map.shape) < self.p_burn_out)] = (
                4  # burnt
            )

            self.state = new_map

    def step(self, action):
        # RL model has provided (x,y) as floats in the range [0,1], need to scale and clip.
        x = int(action[0] * (self.original_map.shape[0]-1))
        y = int(action[1] * (self.original_map.shape[1]-1))

        # put out fires where the model specified
        frame = self.state.copy()
        num_fires_extinguished = 0
        did_extinguish_fire = 0
        for i, j in iterate_within_circular_radius(self.state, x, y, self.water_radius):
            if self.state[i][j] == LABELS["fire"]:
                self.state[i][j] = LABELS["burnt"]
                num_fires_extinguished = num_fires_extinguished + 1
                did_extinguish_fire = 1

            # put water to show where the action was for this step (just in the video frame)
            frame[i][j] = LABELS["water"]

        self.fire_out_step_count = self.fire_out_step_count + did_extinguish_fire

        # count the number of forest and structures remaining
        forest_count = np.sum(self.state == LABELS["forest"])
        structure_count = np.sum(self.state == LABELS["structure"])
        fire_count = np.sum(self.state == LABELS["fire"])

        # print(f"Num Fires Extinguished: {num_fires_extinguished}")
        # print(f"Forest Count {forest_count}")
        # print(f"Structure Count {structure_count}")

        # compute reward
        # reward = 0.001*(
        #     forest_count*self.forest_reward+structure_count*self.structure_reward-fire_count*self.fire_punishment
        # )



        # # save frame for video/gui (optional)
        if self.save_frames:
            self.frames.append(frame)

        # run the fire spreading simulation for a set number of frames, before the next action
        self.run_simulation(num_frames=self.num_ticks_per_action)


        if self.step_count >= self.episode_length - 1 or structure_count<100:
            done = True
        else:
            done = False

        self.step_count = self.step_count + 1

        if done:
            reward = 0.001*(
                forest_count*self.forest_reward+structure_count*self.structure_reward-fire_count*self.fire_punishment
            )
        else:
            reward = 0

        # reward = 0.001*num_fires_extinguished
        self.cumulative_reward = self.cumulative_reward + reward

        if done:
            print(f"Episode (landed on fire/total) {self.fire_out_step_count}/{self.step_count} = {self.fire_out_step_count/self.step_count}")
            print(f"Episode reward: {self.cumulative_reward}")



        return np.array(class_array_to_image(self.state)), reward, done, False, {}


def iterate_within_circular_radius(matrix, x, y, r):
    """
    :param matrix: The map
    :param x: x coordinate
    :param y: y coordinate
    :param r: radius
    :return: all coordinates within r distance of x,y to iterate through
    """
    n = matrix.shape[0]  # assuming square nxn matrix

    # Determine bounds first (clip to edges)
    x_min = max(x - r, 0)
    x_max = min(x + r, n - 1)
    y_min = max(y - r, 0)
    y_max = min(y + r, n - 1)

    # Iterate over clipped square, but filter by circular radius
    for i in range(x_min, x_max + 1):
        for j in range(y_min, y_max + 1):
            if (i - x) ** 2 + (j - y) ** 2 <= r**2:
                yield (i, j)
