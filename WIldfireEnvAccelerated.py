import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import scipy.signal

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
        fire_out_reward = 1,
        episode_length=10000,
        fire_punishment_end = 0,
        structure_reward_end=0,
        forest_reward_end=0
    ):

        # can observe the map of given shape with 5 possible pixel values
        self.observation_space = spaces.Box(
            low=0, high=5, shape=(map.shape[0], map.shape[1]), dtype=np.int32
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
        self.fire_out_reward = fire_out_reward

        self.fire_punishment_end = fire_punishment_end
        self.forest_reward_end = forest_reward_end
        self.structure_reward_end = structure_reward_end


        self.step_count = 0
        self.episode_length = episode_length

        self.fire_out_step_count = 0

    def reset(self, seed=None, options=None):
        self.step_count = 0
        super().reset(seed=seed)
        self.state = self.original_map.copy()
        self.fire_out_step_count = 0
        self.run_simulation(num_frames=100)
        return self.state, {}

    def run_simulation(self, num_frames):

        total_new_fires = 0  # track across frames

        x_dimension = self.state.shape[0]
        y_dimension = self.state.shape[1]

        total_new_fires = 0

        kernel = np.array([[1,1,1],
                   [1,0,1],
                   [1,1,1]])

        for _ in range(num_frames):

            # spontaneous combustion (same as above)
            n_spont = math.ceil(self.p_spontaneous_combustion * x_dimension * y_dimension)
            xs = np.random.randint(0, x_dimension, size=n_spont)
            ys = np.random.randint(0, y_dimension, size=n_spont)
            mask = self.state[xs, ys] == 1
            self.state[xs[mask], ys[mask]] = 3

            # spread
            n_spread = math.ceil(self.p_spread * x_dimension * y_dimension)
            xs = np.random.randint(0, x_dimension, size=n_spread)
            ys = np.random.randint(0, y_dimension, size=n_spread)
            mask = (self.state[xs, ys] == 1) | (self.state[xs, ys] == 2)
            self.state[xs[mask], ys[mask]] = 3

            # burn out
            n_bout= math.ceil(self.p_spontaneous_combustion * x_dimension * y_dimension)
            xs = np.random.randint(0, x_dimension, size=n_bout)
            ys = np.random.randint(0, y_dimension, size=n_bout)
            mask = self.state[xs, ys] == 3
            self.state[xs[mask], ys[mask]] = 4



        return total_new_fires

    def step(self, action):
        # RL model has provided (x,y) as floats in the range [0,1], need to scale and clip.
        x = int(action[0]*255)
        y = int(action[1]*255)

        # put out fires where the model specified
        frame = self.state.copy()
        num_fires_extinguished = 0
        did_extinguish_fire = 0
        for i, j in iterate_within_circular_radius(self.state, x, y, self.water_radius):
            if self.state[i][j] == 3:
                self.state[i][j] = 4
                num_fires_extinguished = num_fires_extinguished + 1
                did_extinguish_fire=1

            # put water to show where the action was for this step (just in the video frame)
            frame[i][j] = 0

        self.fire_out_step_count = self.fire_out_step_count+did_extinguish_fire


        # count the number of forest and structures remaining
        forest_count = np.sum(self.state == 1)
        structure_count = np.sum(self.state == 2)
        fire_count = np.sum(self.state == 3)

        # print(f"Num Fires Extinguished: {num_fires_extinguished}")
        # print(f"Forest Count {forest_count}")
        # print(f"Structure Count {structure_count}")

        # compute reward
        # reward = (
        #     num_fires_extinguished
        # )

       
        # # save frame for video/gui (optional)
        if self.save_frames:
            self.frames.append(frame)

        # run the fire spreading simulation for a set number of frames, before the next action
        new_fires = self.run_simulation(num_frames=self.num_ticks_per_action)

        # reward = 1 * (
        #         forest_count * self.forest_reward + structure_count * self.structure_reward - fire_count * self.fire_punishment + self.fire_out_reward*num_fires_extinguished
        # )

        if did_extinguish_fire==0:
            reward = -1
        else:
            reward=0


        if self.step_count >= self.episode_length - 1 or fire_count<1:
            done = True
        else:
            done = False

        self.step_count = self.step_count + 1

        # if done:
        #     print(f"Episode (landed on fire/total) {self.fire_out_step_count}/{self.step_count}")
        #     reward = (
        #         forest_count * self.forest_reward_end + structure_count * self.structure_reward_end - fire_count * self.fire_punishment_end
        # )

        return self.state, reward, done, False, {}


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


def _any_adjacent_equals(matrix, i, j, target):
    rows, cols = matrix.shape

    # Clamp neighborhood to array bounds
    r0 = max(i - 1, 0)
    r1 = min(i + 2, rows)
    c0 = max(j - 1, 0)
    c1 = min(j + 2, cols)

    # Extract local 3x3 region
    region = matrix[r0:r1, c0:c1]

    # Exclude the center element
    center_mask = np.ones_like(region, dtype=bool)
    center_mask[i - r0, j - c0] = False

    # Check if any neighbor equals the target
    return np.any(region[center_mask] == target)