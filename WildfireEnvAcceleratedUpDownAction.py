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
        fire_punishment=10,
        forest_reward=1,
        structure_reward=5,
        fire_out_reward=1,
        episode_length=10000,
        fire_punishment_end=0,
        structure_reward_end=0,
        forest_reward_end=0,
        move_distance=2,
        reward_scale=1,
        render_mode=None
    ):
        super().__init__()

        # Observation space - single channel image normalized to [0, 1]
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(numerical_map.shape[0], numerical_map.shape[1]),
            dtype=np.float32
        )

        # Action space - discrete: 0=up, 1=down, 2=left, 3=right
        self.action_space = spaces.Discrete(4)

        # Store the original map
        self.original_map = numerical_map.copy()
        self.state = None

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
        self.total_fires_extinguished = 0
        self.episode_return = 0.0


        # Agent position
        self.position = [numerical_map.shape[0] // 2, numerical_map.shape[1] // 2]
        self.move_distance = move_distance

        self.reward_scale = reward_scale

        # Create static fire start locations
        self.fire_start_locations = []
        self.fire_start_idx = 0
        for i in range(16):
            f = False
            while not f:
                x = np.random.randint(numerical_map.shape[0])
                y = np.random.randint(numerical_map.shape[1])
                if numerical_map[x][y] == LABELS["forest"]:
                    self.fire_start_locations.append([x, y])
                    f = True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.step_count = 0
        self.fire_out_step_count = 0
        self.total_fires_extinguished = 0
        self.frames = []
        self.episode_return = 0.0

        
        # Reset state
        self.state = self.original_map.copy()
        
        # Start fire at predetermined location
        fire_loc = self.fire_start_locations[self.fire_start_idx % 16]
        self.state[fire_loc[0], fire_loc[1]] = LABELS["fire"]
        self.fire_start_idx += 1
        
        # Reset agent position
        self.position = [self.state.shape[0] // 2, self.state.shape[1] // 2]
        
        # Let fire spread initially
        self.run_simulation(num_frames=30)
        
        obs = self._get_obs()
        info = self._get_info()
        
        return obs, info

    def run_simulation(self, num_frames):
        """Run fire simulation with FIXED state updates."""
        x_dimension, y_dimension = self.state.shape
        total_pixels = x_dimension * y_dimension

        offsets = np.array([
            [-1, -1], [-1, 0], [-1, 1],
            [0, -1], [0, 1],
            [1, -1], [1, 0], [1, 1]
        ])
        n_offsets = len(offsets)

        # Preallocate random numbers
        n_spont_all = np.random.binomial(total_pixels, self.p_spontaneous_combustion, size=num_frames)
        n_bout_all = np.random.binomial(total_pixels, self.p_burn_out, size=num_frames)
        n_spread_all = np.random.binomial(total_pixels, self.p_spread, size=(num_frames, n_offsets))

        max_spont = max(n_spont_all.max(), 1)
        max_bout = max(n_bout_all.max(), 1)
        max_spread = max(n_spread_all.max(), 1)

        # Preallocate coordinates
        spont_xs = np.random.randint(0, x_dimension, size=(num_frames, max_spont))
        spont_ys = np.random.randint(0, y_dimension, size=(num_frames, max_spont))
        bout_xs = np.random.randint(0, x_dimension, size=(num_frames, max_bout))
        bout_ys = np.random.randint(0, y_dimension, size=(num_frames, max_bout))
        spread_xs = np.random.randint(0, x_dimension, size=(num_frames, n_offsets, max_spread))
        spread_ys = np.random.randint(0, y_dimension, size=(num_frames, n_offsets, max_spread))

        for frame_idx in range(num_frames):
            new_map = self.state.copy()  # Copy current state
            
            # Spontaneous combustion
            n_spont = n_spont_all[frame_idx]
            if n_spont > 0:
                xs = spont_xs[frame_idx, :n_spont]
                ys = spont_ys[frame_idx, :n_spont]
                mask = new_map[xs, ys] == LABELS["forest"]
                new_map[xs[mask], ys[mask]] = LABELS["fire"]

            # Fire spread - check current state, write to new_map
            for j, (dx, dy) in enumerate(offsets):
                n_spread = n_spread_all[frame_idx, j]
                if n_spread > 0:
                    xs = spread_xs[frame_idx, j, :n_spread]
                    ys = spread_ys[frame_idx, j, :n_spread]
                    nx = np.clip(xs + dx, 0, x_dimension - 1)
                    ny = np.clip(ys + dy, 0, y_dimension - 1)
                    # Check if fire exists in current state
                    mask = (self.state[xs, ys] == LABELS["fire"]) & (
                        (new_map[nx, ny] == LABELS["forest"]) |
                        (new_map[nx, ny] == LABELS["structure"])
                    )
                    new_map[nx[mask], ny[mask]] = LABELS["fire"]

            # Burn out
            n_bout = n_bout_all[frame_idx]
            if n_bout > 0:
                xs = bout_xs[frame_idx, :n_bout]
                ys = bout_ys[frame_idx, :n_bout]
                mask = self.state[xs, ys] == LABELS["fire"]
                new_map[xs[mask], ys[mask]] = LABELS["burnt"]

            self.state = new_map  # CRITICAL FIX: Update state each frame

    def step(self, action):
        # increment step count at the start or end
        self.step_count += 1

        # Move agent based on action
        if action == 0:  # Up
            self.position[0] = self.position[0] + self.move_distance
        elif action == 1:  # Down
            self.position[0] = self.position[0] - self.move_distance
        elif action == 2:  # Right
            self.position[1] = self.position[1] + self.move_distance
        elif action == 3:  # Left
            self.position[1] = self.position[1] - self.move_distance

        # Clamp position to map bounds
        self.position[0] = np.clip(self.position[0], 0, self.state.shape[0] - 1)
        self.position[1] = np.clip(self.position[1], 0, self.state.shape[1] - 1)

        # Extinguish fires within radius
        # num_fires_extinguished = 0
        # did_extinguish_fire = False
        
        num_fires_extinguished = 0
        for i, j in iterate_within_circular_radius(self.state, self.position[0], self.position[1], self.water_radius):
            if self.state[i, j] == LABELS["fire"]:
                self.state[i, j] = LABELS["burnt"]
                num_fires_extinguished += 1

        self.fire_out_step_count += int(num_fires_extinguished > 0)
        self.total_fires_extinguished += num_fires_extinguished

        # Save frame for video
        if self.save_frames:
            frame = self.state.copy()
            for i, j in iterate_within_circular_radius(self.state, self.position[0], self.position[1], self.water_radius):
                frame[i, j] = LABELS['action']
            self.frames.append(frame)

        # Run fire simulation
        self.run_simulation(num_frames=self.num_ticks_per_action)

        # Reward
        reward = -0.05 + num_fires_extinguished * 1.0
        self.episode_return += reward

        # Termination & truncation
        fire_count = np.sum(self.state == LABELS["fire"])
        terminated = fire_count == 0
        truncated = self.step_count >= self.episode_length

        # Observation and info
        obs = self._get_obs()
        info = self._get_info()
        info['num_fires_extinguished'] = num_fires_extinguished

        reward *= self.reward_scale

        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        """Get observation - normalized grayscale."""
        obs = numerical_array_to_grayscale(self.state)
        obs = np.asarray(obs, dtype=np.float32) / 255.0  # Normalize to [0, 1]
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
            'agent_position': self.position.copy(),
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
    """
    n, m = matrix.shape

    x_min = max(x - r, 0)
    x_max = min(x + r, n - 1)
    y_min = max(y - r, 0)
    y_max = min(y + r, m - 1)

    for i in range(x_min, x_max + 1):
        for j in range(y_min, y_max + 1):
            if (i - x) ** 2 + (j - y) ** 2 <= r ** 2:
                yield (i, j)