"""
PPO training script for Wildfire Environment
Based on CleanRL's PPO implementation with WandB integration
"""

import os
import random
import time
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
import wandb

from wildfire_env_debug import WildfireEnv, LABELS
from utils.map_generator import class_array_to_image, numerical_array_to_string_grid
import imageio


@dataclass
class Args:
    exp_name: str = "wildfire_ppo_debug2"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = False
    track: bool = True  # Enable WandB tracking
    wandb_project_name: str = "wildfire-rl"
    wandb_entity: str = None  # Optional: will use default account if None
    
    # Algorithm specific arguments
    env_id: str = "Wildfire-v0"
    total_timesteps: int = 10_000_000
    learning_rate: float = 3e-4
    num_envs: int = 4
    num_steps: int = 2048  # Steps per env per rollout
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = None
    
    # Environment specific
    map_size: int = 64
    water_radius: int = 2
    episode_length: int = 500
    use_real_maps: bool = False  # Set to True to use OSM data
    
    # Evaluation
    eval_freq: int = 10  # Evaluate every N updates
    save_videos: bool = True  # Save episode visualizations
    video_freq: int = 50  # Save video every N iterations
    
    # Computed
    batch_size: int = None
    minibatch_size: int = None
    num_iterations: int = None

    def __post_init__(self):
        self.batch_size = int(self.num_envs * self.num_steps)
        self.minibatch_size = int(self.batch_size // self.num_minibatches)
        self.num_iterations = self.total_timesteps // self.batch_size


def generate_synthetic_map(size, num_structures=10, num_forests=50, structure_size=3, forest_size=5):
    """
    Generate a synthetic map for training.
    Returns a numerical array with class labels.
    """
    # Start with all plant (forest)
    map_array = np.ones((size, size), dtype=np.int32) * LABELS["forest"]
    
    # Add some water bodies
    num_water = np.random.randint(3, 8)
    for _ in range(num_water):
        cx, cy = np.random.randint(10, size-10, 2)
        radius = np.random.randint(3, 8)
        y, x = np.ogrid[:size, :size]
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        map_array[mask] = LABELS["water"]
    
    # Add forest patches (denser vegetation)
    for _ in range(num_forests):
        cx = np.random.randint(forest_size, size - forest_size)
        cy = np.random.randint(forest_size, size - forest_size)
        width = np.random.randint(forest_size, forest_size * 2)
        height = np.random.randint(forest_size, forest_size * 2)
        map_array[cx:cx+width, cy:cy+height] = LABELS["forest"]
    
    # Add structures (buildings)
    for _ in range(num_structures):
        cx = np.random.randint(structure_size, size - structure_size)
        cy = np.random.randint(structure_size, size - structure_size)
        width = np.random.randint(structure_size, structure_size * 2)
        height = np.random.randint(structure_size, structure_size * 2)
        map_array[cx:cx+width, cy:cy+height] = LABELS["structure"]
    
    return map_array


def load_real_map(lat, lon, width_km=50):
    """
    Load a real map from OpenStreetMap.
    Converts class strings to numerical labels.
    """
    from utils.map_generator import fetch_and_rasterize
    
    class_array, _ = fetch_and_rasterize(lat, lon, width_km)
    
    # Convert string class array to numerical
    label_map = {
        "water": LABELS["water"],
        "human": LABELS["structure"],
        "plant": LABELS["forest"],
        "natural": LABELS["forest"],
        "background": LABELS["forest"],
    }
    
    numerical_map = np.vectorize(lambda x: label_map.get(x, LABELS["forest"]))(class_array)
    return numerical_map.astype(np.int32)


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        
        # Get observation and action space dimensions
        obs_shape = envs.single_observation_space.shape
        
        # Improved CNN with less aggressive downsampling for 64x64 input
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(obs_shape[0], 32, 4, stride=2, padding=1)),  # 64->32
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2, padding=1)),  # 32->16
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 128, 3, stride=2, padding=1)),  # 16->8
            nn.ReLU(),
            layer_init(nn.Conv2d(128, 128, 3, stride=1, padding=1)),  # 8->8 (preserve detail)
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Calculate the size of flattened features
        with torch.no_grad():
            sample_input = torch.zeros(1, *obs_shape)
            n_flatten = self.network(sample_input).shape[1]
        
        # Deeper actor head (policy) for better spatial reasoning
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, np.prod(envs.single_action_space.shape)), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.zeros(1, np.prod(envs.single_action_space.shape)))
        
        # Deeper critic head (value function)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 256)),
            nn.ReLU(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

    def get_value(self, x):
        return self.critic(self.network(x / 255.0))

    def get_action_and_value(self, x, action=None):
        hidden = self.network(x / 255.0)
        action_mean = self.actor_mean(hidden)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        
        if action is None:
            action = probs.sample()
        
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(hidden)


def make_env(args, seed, idx, record_video=False):
    def thunk():
        # Generate map based on settings
        if args.use_real_maps:
            # Use different locations for variety
            locations = [
                (46.532889, -81.024972),  # Ontario
                (37.7749, -122.4194),      # San Francisco
                (34.0522, -118.2437),      # Los Angeles
                (45.5152, -122.6784),      # Portland
            ]
            lat, lon = locations[idx % len(locations)]
            numerical_map = load_real_map(lat, lon, width_km=10)
            # Resize if needed
            if numerical_map.shape[0] != args.map_size:
                from scipy.ndimage import zoom
                scale = args.map_size / numerical_map.shape[0]
                numerical_map = zoom(numerical_map, order=0, zoom=scale)
        else:
            # Generate synthetic map
            numerical_map = generate_synthetic_map(
                args.map_size,
                num_structures=10,
                num_forests=50,
                structure_size=3,
                forest_size=5
            )
        
        env = WildfireEnv(
            numerical_map=numerical_map,
            num_ticks_per_action=1,  # REDUCED: Agent acts more frequently
            water_radius=args.water_radius,
            episode_length=args.episode_length,
            p_spread=0.000003,  # Moderate spread rate
            p_burn_out=0.0,  # Fires burn longer
            # CRITICAL: Fixed reward scaling
            fire_punishment=0.001,  # MUCH smaller - was killing learning!
            forest_reward=0.0,  # Don't reward forest (neutral)
            structure_reward=0.1,  # Reward saving structures
            fire_out_reward=10.0,  # BIG reward for extinguishing fires
            save_frames=record_video,
            render_mode="rgb_array" if record_video else None,
        )
        
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        
        return env
    
    return thunk


def save_episode_video(env, agent, device, save_path, max_steps=500):
    """Run one episode and save frames as video and GIF."""
    obs, _ = env.reset()
    frames = []
    done = False
    step = 0
    
    while not done and step < max_steps:
        # Get agent's action
        with torch.no_grad():
            obs_tensor = torch.Tensor(obs).unsqueeze(0).to(device)
            action, _, _, _ = agent.get_action_and_value(obs_tensor)
            action = action.cpu().numpy()[0]
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
    
    # Get saved frames from environment
    if hasattr(env, 'frames') and len(env.frames) > 0:
        # Convert frames to RGB images
        for frame in env.frames:
            # Convert numerical array to string grid then to image
            string_grid = numerical_array_to_string_grid(frame)
            img = class_array_to_image(string_grid)
            frames.append(np.array(img))
        
        # Save as MP4
        imageio.mimsave(save_path + '.mp4', frames, fps=10)
        
        # Save as GIF (every 3rd frame for smaller size)
        imageio.mimsave(save_path + '.gif', frames[::3], fps=3, loop=0)
        
        print(f"Saved video to {save_path}.mp4 and {save_path}.gif ({len(frames)} frames)")
        return save_path + '.gif'
    
    return None


def train(args):
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    
    if args.track:
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f"Using device: {device}")

    # Environment setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args, args.seed, i) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    # Create a separate environment for video recording
    if args.save_videos:
        video_env = make_env(args, args.seed + 1000, 0, record_video=True)()
        os.makedirs("videos", exist_ok=True)

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # Start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Annealing the rate if instructed to do so
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # Action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # Execute the game and log data
            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            # Log episode metrics
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        print(f"global_step={global_step}, episodic_return={info['episode']['r']}, episodic_length={info['episode']['l']}")
                        if args.track:
                            wandb.log({
                                "charts/episodic_return": info["episode"]["r"],
                                "charts/episodic_length": info["episode"]["l"],
                                "charts/fire_out_step_count": info.get("fire_out_step_count", 0),
                                "charts/final_fire_count": info.get("fire_count", 0),
                                "charts/final_forest_count": info.get("forest_count", 0),
                                "charts/final_structure_count": info.get("structure_count", 0),
                            }, step=global_step)

        # Bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # Flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # Calculate approx_kl
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # Log training metrics
        if args.track:
            wandb.log({
                "charts/learning_rate": optimizer.param_groups[0]["lr"],
                "losses/value_loss": v_loss.item(),
                "losses/policy_loss": pg_loss.item(),
                "losses/entropy": entropy_loss.item(),
                "losses/old_approx_kl": old_approx_kl.item(),
                "losses/approx_kl": approx_kl.item(),
                "losses/clipfrac": np.mean(clipfracs),
                "losses/explained_variance": explained_var,
                "charts/SPS": int(global_step / (time.time() - start_time)),
            }, step=global_step)

        print(f"Iteration {iteration}/{args.num_iterations}, SPS: {int(global_step / (time.time() - start_time))}")

        # Save video periodically
        if args.save_videos and iteration % args.video_freq == 0:
            video_path = f"videos/{run_name}_iter{iteration}"
            gif_path = save_episode_video(video_env, agent, device, video_path)
            
            if gif_path and args.track:
                # Log to WandB
                wandb.log({
                    "videos/agent_behavior": wandb.Video(gif_path, fps=3, format="gif"),
                    "videos/iteration": iteration,
                }, step=global_step)

    # Save model
    model_path = f"models/{run_name}.pth"
    os.makedirs("models", exist_ok=True)
    torch.save(agent.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    envs.close()
    if args.save_videos:
        video_env.close()
    if args.track:
        wandb.finish()


if __name__ == "__main__":
    args = Args()
    train(args)