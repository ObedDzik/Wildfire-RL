import math
import gymnasium as gym
import numpy as np
from utils.map_generator import class_array_to_image
from gymnasium import spaces

LABELS = {"water": 0, "forest": 1, "structure": 2, "fire": 3, "burnt": 4}


class WildfireEnv(gym.Env):
    def __init__(
        self,
        map,
        output_type = "image",
        num_ticks_per_action=10,
        water_radius=5,
        start_frames = 100,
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
        
        """
        Initialize the wildfire environment.

        Parameters
        ----------
        map : np.ndarray | str
            Initial map array.
        output_type : {"image", "array"}
            Type of observation returned each step. Match this to the input type of the RL NN.
        num_ticks_per_action : int
            How many internal sim ticks run per agent action.
        water_radius : int
            Radius of water drop effect around chosen coordinates.
        start_frames : int
            Number of frames to run the simulation before the agent can take the first action.
        p_spontanious_combustion : float
            Per pixel probability each tick that an unburnt forest ignites.
        p_spread : float
            Per tick probability that nearby burning pixels ignite neighbors.
        p_burn_out : float
            Per tick probability that 'fire' becomes 'burnt' (and will no longer spread).
        save_frames : bool
            If True, store each frame for video.
        fire_punishment : float
            Per step penalty for number of current fires.
        forest_reward : float
            Reward per timestep for each existing healthy forest pixel.
        structure_reward : float
            Reward for structure pixels that remain unburnt.
        fire_out_reward : float
            Reward given when a fire cell is put out by the agent.
        episode_length : int
            Maximum steps in an episode.
        fire_punishment_end : float
            Penalty for number of fires at episode end.
        structure_reward_end : float
            Reward for structures at episode end.
        forest_reward_end : float
            Reward for forests at episode end.
        """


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
        
        self.start_frames = start_frames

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
        
        self.output_type = output_type

        self.step_count = 0
        self.episode_length = episode_length

        self.fire_out_step_count = 0

        self._start_random_fire_on_map()

    def _process_state(self, state):
        """
        Helper to handle state postprocessing, converts it to the format that the RL wants to see.
        """

        if self.output_type == "image":
            return np.array(class_array_to_image(state))
        elif self.output_type == "array":
            return state
        
    def _start_random_fire_on_map(self):
        f = False
        while not f:
            x = np.random.randint(self.state.shape[0])
            y = np.random.randint(self.state.shape[1])
            if self.state[x][y] == LABELS["forest"]:
                self.state[x][y] = LABELS["fire"]
                f = True 
    
    def reset(self, seed=None, options=None):
        self.step_count = 0
        super().reset(seed=seed)
        self.state = self.original_map.copy()
        self._start_random_fire_on_map()
        self.fire_out_step_count = 0
        self.run_simulation(num_frames=self.start_frames)
        return self._process_state(self.state), {}

    def run_simulation(self, num_frames):
        new_map = self.state.copy()

        x_dimension, y_dimension = self.state.shape
        total_pixels = x_dimension * y_dimension

        offsets = np.array([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1], [0, 1],
            [1, -1], [1, 0], [1, 1]
        ])
        n_offsets = len(offsets)

        # --- Preallocate random numbers for all frames ---
        # Each entry per frame
        n_spont_all = np.random.binomial(total_pixels, self.p_spontaneous_combustion, size=num_frames)
        n_bout_all = np.random.binomial(total_pixels, self.p_burn_out, size=num_frames)
        n_spread_all = np.random.binomial(total_pixels, self.p_spread, size=(num_frames, n_offsets))

        # Find max number of samples for array sizing
        max_spont = n_spont_all.max()
        max_bout = n_bout_all.max()
        max_spread = n_spread_all.max()

        # Preallocate coordinate arrays
        spont_xs = np.random.randint(0, x_dimension, size=(num_frames, max_spont))
        spont_ys = np.random.randint(0, y_dimension, size=(num_frames, max_spont))

        bout_xs = np.random.randint(0, x_dimension, size=(num_frames, max_bout))
        bout_ys = np.random.randint(0, y_dimension, size=(num_frames, max_bout))

        spread_xs = np.random.randint(0, x_dimension, size=(num_frames, n_offsets, max_spread))
        spread_ys = np.random.randint(0, y_dimension, size=(num_frames, n_offsets, max_spread))
        # ------------------------------------------------

        total_new_fires = 0

        for frame_idx in range(num_frames):
            # --- Spontaneous combustion ---
            n_spont = n_spont_all[frame_idx]
            xs = spont_xs[frame_idx, :n_spont]
            ys = spont_ys[frame_idx, :n_spont]
            mask = self.state[xs, ys] == LABELS["forest"]
            new_map[xs[mask], ys[mask]] = LABELS["fire"]

            # --- Spread ---
            for j, (dx, dy) in enumerate(offsets):
                n_spread = n_spread_all[frame_idx, j]
                xs = spread_xs[frame_idx, j, :n_spread]
                ys = spread_ys[frame_idx, j, :n_spread]
                nx = np.clip(xs + dx, 0, x_dimension - 1)
                ny = np.clip(ys + dy, 0, y_dimension - 1)
                mask = (self.state[xs, ys] == LABELS["fire"]) & (
                    (self.state[nx, ny] == LABELS["forest"]) |
                    (self.state[nx, ny] == LABELS["structure"])
                )
                new_map[nx[mask], ny[mask]] = LABELS["fire"]

            # --- Burn out ---
            n_bout = n_bout_all[frame_idx]
            xs = bout_xs[frame_idx, :n_bout]
            ys = bout_ys[frame_idx, :n_bout]
            mask = self.state[xs, ys] == LABELS["fire"]
            new_map[xs[mask], ys[mask]] = LABELS["burnt"]

        self.state = new_map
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

        reward = 1 * (
                forest_count * self.forest_reward + structure_count * self.structure_reward - fire_count * self.fire_punishment + self.fire_out_reward*num_fires_extinguished
        )


        if self.step_count >= self.episode_length - 1:
            done = True
        
        # I use this if we want to reward it for putting out all fire although you can try different options.
        # elif fire_count<1:
        #     # reward = 100
        #     done=True
    
        else:
            done = False

        self.step_count = self.step_count + 1

        # if done:
        #     print(f"Episode (landed on fire/total) {self.fire_out_step_count}/{self.step_count}")
        #     reward = (
        #         forest_count * self.forest_reward_end + structure_count * self.structure_reward_end - fire_count * self.fire_punishment_end
        # )

        return self._process_state(self.state), reward, done, False, {}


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