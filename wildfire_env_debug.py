import math
import gymnasium as gym
import numpy as np
from utils.map_generator import class_array_to_image
from utils.map_generator import numerical_array_to_string_grid, numerical_array_to_grayscale
from gymnasium import spaces

LABELS = {"water": 0, "forest": 1, "structure": 2, "fire": 3, "burnt": 4, "action": 5}


class WildfireEnv(gym.Env):
    def __init__(
        self,
        numerical_map,
        num_ticks_per_action=10,
        water_radius=5,
        p_spontanious_combustion=0.000001,
        p_spread=0.01,
        p_burn_out=0.003,
        save_frames=False,
        fire_punishment=0.1,  # Reduced for better scaling
        forest_reward=0.01,
        structure_reward=0.05,
        fire_out_reward=1.0,
        episode_length=10000,
        fire_punishment_end=0,
        structure_reward_end=0,
        forest_reward_end=0,
        render_mode=None
    ):
        super().__init__()

        # Observation space - grayscale image
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(1, numerical_map.shape[0], numerical_map.shape[1]),
            dtype=np.uint8
        )

        # Action space - continuous [x,y] in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Store the original map
        self.original_map = numerical_map.copy()
        self.state = None  # Will be set in reset()

        # Simulation parameters
        self.num_ticks_per_action = num_ticks_per_action
        self.water_radius = water_radius
        self.p_spontaneous_combustion = p_spontanious_combustion
        self.p_spread = p_spread
        self.p_burn_out = p_burn_out
        
        # Rendering
        self.render_mode = render_mode
        self.save_frames = save_frames
        self.frames = []

        # Reward parameters
        self.fire_punishment = fire_punishment
        self.forest_reward = forest_reward
        self.structure_reward = structure_reward
        self.fire_out_reward = fire_out_reward
        self.fire_punishment_end = fire_punishment_end
        self.forest_reward_end = forest_reward_end
        self.structure_reward_end = structure_reward_end

        # Episode tracking
        self.step_count = 0
        self.episode_length = episode_length
        self.fire_out_step_count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.step_count = 0
        self.fire_out_step_count = 0
        self.total_fires_extinguished = 0  # Reset counter
        self.frames = []
        
        # Reset state
        self.state = self.original_map.copy()
        
        # Start a random fire in a forest cell
        forest_indices = np.argwhere(self.state == LABELS["forest"])
        if len(forest_indices) > 0:
            random_idx = self.np_random.integers(0, len(forest_indices))
            x, y = forest_indices[random_idx]
            self.state[x, y] = LABELS["fire"]
        
        # Let fire spread initially
        self.run_simulation(num_frames=100)
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, info

    def run_simulation(self, num_frames):
        """Run fire simulation for multiple frames with vectorized operations."""
        x_dimension, y_dimension = self.state.shape
        total_pixels = x_dimension * y_dimension

        offsets = np.array([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1], [0, 1],
            [1, -1], [1, 0], [1, 1]
        ])
        n_offsets = len(offsets)

        # Preallocate random numbers for all frames
        n_spont_all = np.random.binomial(total_pixels, self.p_spontaneous_combustion, size=num_frames)
        n_bout_all = np.random.binomial(total_pixels, self.p_burn_out, size=num_frames)
        n_spread_all = np.random.binomial(total_pixels, self.p_spread, size=(num_frames, n_offsets))

        max_spont = n_spont_all.max() if n_spont_all.max() > 0 else 1
        max_bout = n_bout_all.max() if n_bout_all.max() > 0 else 1
        max_spread = n_spread_all.max() if n_spread_all.max() > 0 else 1

        # Preallocate coordinate arrays
        spont_xs = np.random.randint(0, x_dimension, size=(num_frames, max_spont))
        spont_ys = np.random.randint(0, y_dimension, size=(num_frames, max_spont))
        bout_xs = np.random.randint(0, x_dimension, size=(num_frames, max_bout))
        bout_ys = np.random.randint(0, y_dimension, size=(num_frames, max_bout))
        spread_xs = np.random.randint(0, x_dimension, size=(num_frames, n_offsets, max_spread))
        spread_ys = np.random.randint(0, y_dimension, size=(num_frames, n_offsets, max_spread))

        for frame_idx in range(num_frames):
            new_map = self.state.copy()
            
            # Spontaneous combustion
            n_spont = n_spont_all[frame_idx]
            if n_spont > 0:
                xs = spont_xs[frame_idx, :n_spont]
                ys = spont_ys[frame_idx, :n_spont]
                mask = new_map[xs, ys] == LABELS["forest"]  # Check new_map
                new_map[xs[mask], ys[mask]] = LABELS["fire"]

            # Fire spread to neighbors - FIXED: Check current state, write to new_map
            for j, (dx, dy) in enumerate(offsets):
                n_spread = n_spread_all[frame_idx, j]
                if n_spread > 0:
                    xs = spread_xs[frame_idx, j, :n_spread]
                    ys = spread_ys[frame_idx, j, :n_spread]
                    nx = np.clip(xs + dx, 0, x_dimension - 1)
                    ny = np.clip(ys + dy, 0, y_dimension - 1)
                    # Check if source has fire AND target is flammable
                    mask = (self.state[xs, ys] == LABELS["fire"]) & (
                        (new_map[nx, ny] == LABELS["forest"]) |
                        (new_map[nx, ny] == LABELS["structure"])
                    )
                    new_map[nx[mask], ny[mask]] = LABELS["fire"]

            # Burn out - happens AFTER spread
            n_bout = n_bout_all[frame_idx]
            if n_bout > 0:
                xs = bout_xs[frame_idx, :n_bout]
                ys = bout_ys[frame_idx, :n_bout]
                # Only burn out fires that existed at start of this frame
                mask = self.state[xs, ys] == LABELS["fire"]
                new_map[xs[mask], ys[mask]] = LABELS["burnt"]

            self.state = new_map

    def step(self, action):
        # Convert action from [-1, 1] to pixel coordinates
        x_shifted = (action[0] + 1) / 2  # [0, 1]
        y_shifted = (action[1] + 1) / 2  # [0, 1]
        x = int(np.clip(x_shifted * self.state.shape[0], 0, self.state.shape[0] - 1))
        y = int(np.clip(y_shifted * self.state.shape[1], 0, self.state.shape[1] - 1))

        # Count fires BEFORE agent action
        fire_count_before = np.sum(self.state == LABELS["fire"])
        
        # Extinguish fires within radius
        num_fires_extinguished = 0
        did_extinguish_fire = False
        
        # Store counts before action
        structure_count = np.sum(self.state == LABELS["structure"])
        
        for i, j in iterate_within_circular_radius(self.state, x, y, self.water_radius):
            if self.state[i, j] == LABELS["fire"]:
                self.state[i, j] = LABELS["burnt"]
                num_fires_extinguished += 1
                did_extinguish_fire = True

        if did_extinguish_fire:
            self.fire_out_step_count += 1
        
        # Track cumulative fires extinguished by agent
        self.total_fires_extinguished += num_fires_extinguished

        # Save frame if needed (before simulation)
        if self.save_frames:
            frame = self.state.copy()
            for i, j in iterate_within_circular_radius(self.state, x, y, self.water_radius):
                frame[i, j] = LABELS['action']
            self.frames.append(frame)

        # Run fire simulation
        self.run_simulation(num_frames=self.num_ticks_per_action)

        # Count state AFTER simulation
        forest_count_after = np.sum(self.state == LABELS["forest"])
        structure_count_after = np.sum(self.state == LABELS["structure"])
        fire_count_after = np.sum(self.state == LABELS["fire"])

        # DEBUG: Print if fires disappeared without agent action
        if fire_count_before > num_fires_extinguished and fire_count_after == 0 and self.step_count < 10:
            print(f"DEBUG Step {self.step_count}: Fires before={fire_count_before}, "
                  f"extinguished={num_fires_extinguished}, after={fire_count_after}, "
                  f"p_burn_out={self.p_burn_out}")

        # Calculate reward based ONLY on agent's actions, not passive state
        reward = self.fire_out_reward * num_fires_extinguished
        
        # Optional: Add sparse reward for saving structures
        if structure_count != structure_count_after:
            structures_lost = structure_count - structure_count_after
            reward -= structures_lost * 10.0  # Big penalty for losing structures

        # Check termination
        self.step_count += 1
        
        terminated = False
        truncated = False
        
        # Episode ends if fire is out or max steps reached
        if fire_count_after == 0:
            terminated = True
            # Only give bonus if agent actually extinguished fires
            if self.total_fires_extinguished > 10:  # Threshold to prevent lucky wins
                reward += self.all_fires_out_bonus
        elif self.step_count >= self.episode_length:
            truncated = True

        obs = self._get_obs()
        info = self._get_info()
        info['num_fires_extinguished'] = num_fires_extinguished

        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        """Get observation - grayscale version of current state."""
        obs = numerical_array_to_grayscale(self.state)
        obs = np.expand_dims(obs, axis=0)
        return obs

    def _get_info(self):
        """Get info dict."""
        return {
            'step_count': self.step_count,
            'fire_out_step_count': self.fire_out_step_count,
            'total_fires_extinguished': self.total_fires_extinguished,
            'forest_count': np.sum(self.state == LABELS["forest"]),
            'structure_count': np.sum(self.state == LABELS["structure"]),
            'fire_count': np.sum(self.state == LABELS["fire"]),
        }

    def render(self):
        """Render the environment."""
        if self.render_mode == "rgb_array":
            return class_array_to_image(self.state)
        return None

    def close(self):
        """Clean up resources."""
        pass


def iterate_within_circular_radius(matrix, x, y, r):
    """
    Generate coordinates within circular radius of (x, y).
    
    :param matrix: The map
    :param x: x coordinate
    :param y: y coordinate
    :param r: radius
    :return: Generator of (i, j) coordinates within radius
    """
    n, m = matrix.shape

    # Determine bounds (clip to edges)
    x_min = max(x - r, 0)
    x_max = min(x + r, n - 1)
    y_min = max(y - r, 0)
    y_max = min(y + r, m - 1)

    # Iterate over clipped square, filter by circular radius
    for i in range(x_min, x_max + 1):
        for j in range(y_min, y_max + 1):
            if (i - x) ** 2 + (j - y) ** 2 <= r ** 2:
                yield (i, j)