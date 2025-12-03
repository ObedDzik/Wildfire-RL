"""
PPO training script for Discrete Action Wildfire Environment
Based on CleanRL with WandB integration and video logging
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
from torch.distributions.categorical import Categorical
import wandb
import imageio

from WildfireEnvAcceleratedUpDownAction import WildfireEnv
from utils.map_generator import numerical_array_to_string_grid, class_array_to_image
from gymnasium.wrappers import TimeLimit


@dataclass
class Args:
    exp_name: str = "wildfire_ppo_discrete_updown"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = True
    wandb_project_name: str = "wildfire-rl"
    wandb_entity: str = None
    
    # Algorithm specific
    total_timesteps: int = 8_000_000
    learning_rate: float = 3e-4
    num_envs: int = 4
    num_steps: int = 2048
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
    map_path: str = "map.npy"
    episode_length: int = 1024
    water_radius: int = 7
    move_distance: int = 10
    reward_scale: float = 1/100
    
    # Video saving
    save_videos: bool = True
    video_freq: int = 5
    
    # Computed
    batch_size: int = None
    minibatch_size: int = None
    num_iterations: int = None

    def __post_init__(self):
        self.batch_size = int(self.num_envs * self.num_steps)
        self.minibatch_size = int(self.batch_size // self.num_minibatches)
        self.num_iterations = self.total_timesteps // self.batch_size


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        
        obs_shape = envs.single_observation_space.shape
        n_actions = envs.single_action_space.n
        
        # Add channel dimension handling
        if len(obs_shape) == 2:  # (H, W)
            n_input_channels = 1
            h, w = obs_shape
        else:  # (C, H, W)
            n_input_channels = obs_shape[0]
            h, w = obs_shape[1], obs_shape[2]
        
        # CNN feature extractor
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(n_input_channels, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 128, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        
        # Calculate flattened size
        with torch.no_grad():
            sample = torch.zeros(1, n_input_channels, h, w)
            n_flatten = self.network(sample).shape[1]
        
        # Actor head (discrete actions)
        self.actor = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, n_actions), std=0.01),
        )
        
        # Critic head
        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 1), std=1.0),
        )

    def get_value(self, x):
        # Add channel dimension if needed
        if len(x.shape) == 3:  # (batch, H, W)
            x = x.unsqueeze(1)  # (batch, 1, H, W)
        return self.critic(self.network(x))

    def get_action_and_value(self, x, action=None):
        # Add channel dimension if needed
        if len(x.shape) == 3:  # (batch, H, W)
            x = x.unsqueeze(1)  # (batch, 1, H, W)
        
        hidden = self.network(x)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        
        if action is None:
            action = probs.sample()
        
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)


def make_env(numerical_map, args, seed, idx, record_video=False):
    def thunk():
        env = WildfireEnv(
            numerical_map=numerical_map,
            episode_length=args.episode_length,
            num_ticks_per_action=1,
            p_spread=0.01,
            p_burn_out=0.0001,
            p_spontanious_combustion=0.0,
            water_radius=10,
            move_distance=10,
            reward_scale=1/100,
            save_frames=True,
            fire_punishment=0,
            forest_reward=0,
            structure_reward=0,
            fire_out_reward=1,
        )
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = TimeLimit(env, max_episode_steps=args.episode_length)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        
        return env
    
    return thunk


def save_episode_video(env, agent, device, save_path, max_steps=500):
    """Run one episode and save frames as video."""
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
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"
    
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

    # Load map
    map_data = np.load(args.map_path, allow_pickle=True)
    map_data = map_data[128:, 128:]  # Crop as in your script
    
    # Map class strings to integers
    class_map = {'water': 0, 'plant': 1, 'human': 2, 'fire': 3, 'burnt': 4}
    numerical_map = np.vectorize(lambda x: class_map.get(x, 1))(map_data)
    
    print(f"Map shape: {numerical_map.shape}")

    # Environment setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(numerical_map, args, args.seed, i) for i in range(args.num_envs)]
    )

    # Create video environment
    if args.save_videos:
        video_env = make_env(numerical_map, args, args.seed + 1000, 0, record_video=True)()
        os.makedirs("videos", exist_ok=True)

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs)).to(device).long()
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # Start training
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    for iteration in range(1, args.num_iterations + 1):
        # Anneal learning rate
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        # Collect rollout
        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)

            # Log episode metrics - handle both terminated and truncated
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info and "episode" in info:
                        episode_return = info["episode"]["r"]
                        episode_length = info["episode"]["l"]
                        fires_extinguished = info.get("total_fires_extinguished", 0)
                        final_fires = info.get("fire_count", 0)
                        
                        print(f"global_step={global_step}, "
                              f"episodic_return={episode_return}, "
                              f"episodic_length={episode_length}, "
                              f"fires_ext={fires_extinguished}, "
                              f"fires_remain={final_fires}")
                        
                        if args.track:
                            wandb.log({
                                "charts/episodic_return": episode_return,
                                "charts/episodic_length": episode_length,
                                "charts/total_fires_extinguished": fires_extinguished,
                                "charts/final_fire_count": final_fires,
                            }, step=global_step)

        # Bootstrap value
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

        # Flatten batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimize policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions.long()[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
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
                wandb.log({
                    "videos/agent_behavior": wandb.Video(gif_path, fps=3, format="gif"),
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
    args = Args(map_path="map.npy", episode_length=1024)
    train(args)