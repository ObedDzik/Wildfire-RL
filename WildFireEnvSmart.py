import math
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from scipy.ndimage import distance_transform_edt

LABELS = {"water": 0, "forest": 1, "structure": 2, "fire": 3, "burnt": 4, "action": 5}


class WildfireEnv(gym.Env):
    """Optimized Wildfire environment with faster simulation"""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}

    def __init__(
        self,
        numerical_map,
        num_ticks_per_action=1,
        water_radius=5,
        p_spontanious_combustion=0.0,
        p_spread=0.005,
        p_burn_out=0.0005,
        save_frames=False,
        move_distance=2,
        reward_scale=1.0,
        episode_length=512,
        heat_decay=10.0,
        render_mode=None,
    ):
        super().__init__()

        self.original_map = numerical_map.copy().astype(np.int32)
        h, w = self.original_map.shape

        # Observation: terrain, heat map, agent position
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(3, h, w),
            dtype=np.float32,
        )

        self.action_space = spaces.Discrete(4)

        # Params
        self.num_ticks_per_action = num_ticks_per_action
        self.water_radius = water_radius
        self.p_spontaneous_combustion = p_spontanious_combustion
        self.p_spread = p_spread
        self.p_burn_out = p_burn_out
        self.save_frames = save_frames
        self.frames = []
        self.move_distance = move_distance
        self.reward_scale = reward_scale
        self.episode_length = episode_length
        self.heat_decay = float(heat_decay)
        self.render_mode = render_mode

        # Bookkeeping
        self.step_count = 0
        self.total_fires_extinguished = 0

        # Agent position (center)
        self.position = [h // 2, w // 2]

        # Pre-generate fire start locations
        self.fire_start_locations = []
        self.fire_start_idx = 0
        rng = np.random.RandomState(12345)
        for _ in range(32):
            found = False
            for _ in range(1000):
                x = rng.randint(0, h)
                y = rng.randint(0, w)
                if numerical_map[x, y] == LABELS["forest"]:
                    self.fire_start_locations.append([x, y])
                    found = True
                    break
            if not found:
                break

        self.state = self.original_map.copy()
        
        # Pre-compute heat decay lookup (optimization)
        self._heat_cache = None
        self._last_fire_positions = None

    def _terrain_channel(self):
        mapping = {
            LABELS["water"]: 0.0,
            LABELS["forest"]: 0.33,
            LABELS["structure"]: 0.66,
            LABELS["fire"]: 1.0,
            LABELS["burnt"]: 0.1,
            LABELS["action"]: 0.0,
        }
        terrain = np.zeros_like(self.state, dtype=np.float32)
        for k, v in mapping.items():
            terrain[self.state == k] = v
        return terrain

    def compute_heat_map(self):
        """Optimized heat map computation with caching"""
        fire_mask = (self.state == LABELS["fire"])
        
        if not fire_mask.any():
            return np.zeros_like(self.state, dtype=np.float32)
        
        # Simple approximation: use max pooling instead of distance transform
        # This is MUCH faster and good enough for RL
        fire_positions = np.argwhere(fire_mask)
        
        if len(fire_positions) == 0:
            return np.zeros_like(self.state, dtype=np.float32)
        
        # Create heat map using broadcasting (faster than distance transform)
        h, w = self.state.shape
        y, x = np.ogrid[:h, :w]
        
        # Find minimum distance to any fire
        heat = np.zeros((h, w), dtype=np.float32)
        for fy, fx in fire_positions[:min(len(fire_positions), 100)]:  # Limit to 100 fires for speed
            dist = np.sqrt((y - fy)**2 + (x - fx)**2)
            local_heat = np.exp(-dist / max(1.0, self.heat_decay))
            heat = np.maximum(heat, local_heat)
        
        return np.clip(heat, 0.0, 1.0).astype(np.float32)

    def compute_agent_channel(self):
        ch = np.zeros_like(self.state, dtype=np.float32)
        x, y = int(self.position[0]), int(self.position[1])
        ch[x, y] = 1.0
        return ch

    def _get_obs(self):
        terrain = self._terrain_channel()
        heat = self.compute_heat_map()
        agent_ch = self.compute_agent_channel()
        obs = np.stack([terrain, heat, agent_ch], axis=0).astype(np.float32)
        return obs

    def _get_info(self):
        return {
            "step_count": self.step_count,
            "total_fires_extinguished": int(self.total_fires_extinguished),
            "forest_count": int(np.sum(self.state == LABELS["forest"])),
            "structure_count": int(np.sum(self.state == LABELS["structure"])),
            "fire_count": int(np.sum(self.state == LABELS["fire"])),
            "agent_position": self.position.copy(),
        }

    def run_simulation(self, num_frames):
        """OPTIMIZED: Batch process all frames at once"""
        if num_frames == 0:
            return
            
        x_dimension, y_dimension = self.state.shape
        
        # Pre-allocate masks for all operations
        forest_mask = (self.original_map == LABELS["forest"])
        structure_mask = (self.original_map == LABELS["structure"])
        
        for _ in range(num_frames):
            # Current fire locations
            fire_mask = (self.state == LABELS["fire"])
            
            if not fire_mask.any():
                break
            
            new_state = self.state.copy()
            
            # Spontaneous combustion (vectorized)
            if self.p_spontaneous_combustion > 0:
                combustion_mask = (np.random.random(self.state.shape) < self.p_spontaneous_combustion)
                ignite = forest_mask & combustion_mask
                new_state[ignite] = LABELS["fire"]
            
            # Fire spread (optimized with convolution-like approach)
            if self.p_spread > 0:
                # Dilate fire by 1 pixel in all 8 directions
                from scipy.ndimage import binary_dilation
                dilated_fire = binary_dilation(fire_mask, structure=np.ones((3,3)))
                
                # Random spread within dilated area
                spread_candidates = dilated_fire & ~fire_mask & (forest_mask | structure_mask)
                spread_mask = spread_candidates & (np.random.random(self.state.shape) < self.p_spread)
                new_state[spread_mask] = LABELS["fire"]
            
            # Burn out (vectorized)
            if self.p_burn_out > 0:
                burnout_mask = fire_mask & (np.random.random(self.state.shape) < self.p_burn_out)
                new_state[burnout_mask] = LABELS["burnt"]
            
            self.state = new_state

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.total_fires_extinguished = 0
        self.frames = []
        self.episode_fire_extinguished = 0
        self._heat_cache = None
        self._last_fire_positions = None

        self.state = self.original_map.copy()

        if len(self.fire_start_locations) > 0:
            fire_loc = self.fire_start_locations[self.fire_start_idx % len(self.fire_start_locations)]
            self.fire_start_idx += 1
            self.state[fire_loc[0], fire_loc[1]] = LABELS["fire"]

        h, w = self.state.shape
        self.position = [h // 2, w // 2]

        # Let fire spread initially
        self.run_simulation(num_frames=3)
        
        # Track initial fire count
        self.initial_fire_count = int(np.sum(self.state == LABELS["fire"]))

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action):
        self.step_count += 1

        # Move agent
        if action == 0:  # Up
            self.position[0] -= self.move_distance
        elif action == 1:  # Down
            self.position[0] += self.move_distance
        elif action == 2:  # Right
            self.position[1] += self.move_distance
        elif action == 3:  # Left
            self.position[1] -= self.move_distance

        self.position[0] = np.clip(self.position[0], 0, self.state.shape[0] - 1)
        self.position[1] = np.clip(self.position[1], 0, self.state.shape[1] - 1)

        # Count fires BEFORE extinguishing
        fire_count_before = int(np.sum(self.state == LABELS["fire"]))

        # Extinguish fires (vectorized)
        x_min = max(0, int(self.position[0] - self.water_radius))
        x_max = min(self.state.shape[0], int(self.position[0] + self.water_radius) + 1)
        y_min = max(0, int(self.position[1] - self.water_radius))
        y_max = min(self.state.shape[1], int(self.position[1] + self.water_radius) + 1)

        submap = self.state[x_min:x_max, y_min:y_max]
        mask = np.fromfunction(
            lambda i, j: (i - (self.position[0] - x_min))**2 + (j - (self.position[1] - y_min))**2 <= self.water_radius**2,
            submap.shape,
            dtype=int
        )
        fire_mask = (submap == LABELS["fire"]) & mask
        num_fires_extinguished = fire_mask.sum()
        submap[fire_mask] = LABELS["burnt"]

        self.total_fires_extinguished += num_fires_extinguished
        self.episode_fire_extinguished += num_fires_extinguished

        # Save frame
        if self.save_frames:
            frame = self.state.copy()
            frame[x_min:x_max, y_min:y_max][mask] = LABELS["action"]
            self.frames.append(frame)

        # Fire simulation
        self.run_simulation(num_frames=self.num_ticks_per_action)

        # Count fires AFTER simulation
        fire_count_after = int(np.sum(self.state == LABELS["fire"]))

        # HYBRID REWARD
        if num_fires_extinguished > 0:
            reward = 0.1
        else:
            reward = -0.05
        
        # Termination
        terminated = fire_count_after == 0
        truncated = self.step_count >= self.episode_length

        # SPARSE TERMINAL REWARD
        if terminated:
            time_ratio = self.step_count / self.episode_length
            efficiency_bonus = (1.0 - time_ratio) * 50.0
            reward += 50.0 + efficiency_bonus
            
        elif truncated:
            fire_growth = fire_count_after - self.initial_fire_count
            
            if fire_growth > 0:
                reward += -100.0 - fire_growth * 0.1
            else:
                fire_ratio = fire_count_after / max(1, self.initial_fire_count)
                reward += -50.0 * fire_ratio

        obs = self._get_obs()
        info = self._get_info()
        info["num_fires_extinguished"] = int(num_fires_extinguished)

        reward *= self.reward_scale

        return obs, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        return None

    def close(self):
        pass