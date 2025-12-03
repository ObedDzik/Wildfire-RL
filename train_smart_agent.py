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
import imageio
from gymnasium.wrappers import TimeLimit, RecordEpisodeStatistics

from WildFireEnvSmart import WildfireEnv
from utils.map_generator import class_array_to_image, numerical_array_to_string_grid

LABELS = {"water": 0, "forest": 1, "structure": 2, "fire": 3, "burnt": 4, "action": 5}


@dataclass
class Args:
    exp_name: str = "wildfire_ppo_improved"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = False
    track: bool = True
    wandb_project_name: str = "wildfire-rl"
    wandb_entity: str = None

    # Algorithm
    total_timesteps: int = 1_000_000
    learning_rate: float = 2.5e-4
    num_envs: int = 8
    num_steps: int = 512
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 16
    update_epochs: int = 8
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = None

    # Environment
    map_path: str = "map.npy"
    episode_length: int = 512
    water_radius: int = 8
    move_distance: int = 4
    reward_scale: float = 1.0

    # Video
    save_videos: bool = True
    video_freq: int = 2

    # Computed
    batch_size: int = None
    minibatch_size: int = None
    num_iterations: int = None

    def __post_init__(self):
        self.batch_size = int(self.num_envs * self.num_steps)
        self.minibatch_size = int(self.batch_size // self.num_minibatches)
        self.num_iterations = max(1, self.total_timesteps // self.batch_size)


# ---------------- PPO Utilities ----------------

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super().__init__()
        obs_shape = envs.single_observation_space.shape
        n_actions = envs.single_action_space.n

        if len(obs_shape) == 3:
            n_input_channels = obs_shape[0]
            h, w = obs_shape[1], obs_shape[2]
        else:
            n_input_channels = 1
            h, w = obs_shape[0], obs_shape[1]

        self.network = nn.Sequential(
            layer_init(nn.Conv2d(n_input_channels, 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 128, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, n_input_channels, h, w)
            n_flatten = self.network(sample).shape[1]

        self.actor = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, n_actions), std=0.01),
        )

        self.critic = nn.Sequential(
            layer_init(nn.Linear(n_flatten, 512)),
            nn.ReLU(),
            layer_init(nn.Linear(512, 1), std=1.0),
        )

    def get_value(self, x):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        return self.critic(self.network(x))

    def get_action_and_value(self, x, action=None):
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        hidden = self.network(x)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)


# ---------------- Environment ----------------

def make_env(numerical_map, args, seed, idx, record_video=False):
    def thunk():
        env = WildfireEnv(
            numerical_map=numerical_map,
            episode_length=args.episode_length,
            num_ticks_per_action=1,
            p_spread=0.003,
            p_burn_out=0.0005,
            p_spontanious_combustion=0.0,
            water_radius=args.water_radius,
            move_distance=args.move_distance,
            reward_scale=args.reward_scale,
            save_frames=record_video,
            heat_decay=12.0,
        )
        env = RecordEpisodeStatistics(env)
        env = TimeLimit(env, max_episode_steps=args.episode_length)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env
    return thunk


# ---------------- Video ----------------

def save_episode_video(env, agent, device, save_path, max_steps=1000):
    print(f"Recording video to {save_path}...")
    
    obs, _ = env.reset()
    frames = []
    done = False
    step = 0
    total_reward = 0

    while not done and step < max_steps:
        with torch.no_grad():
            obs_t = torch.Tensor(obs).unsqueeze(0).to(device)
            action, _, _, _ = agent.get_action_and_value(obs_t)
            action = action.cpu().numpy()[0]
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
        done = terminated or truncated
        step += 1

    print(f"Episode finished: {step} steps, reward={total_reward:.2f}")

    if hasattr(env, "frames") and len(env.frames) > 0:
        print(f"Processing {len(env.frames)} frames...")
        for frame_idx, frame in enumerate(env.frames):
            try:
                string_grid = numerical_array_to_string_grid(frame)
                img = class_array_to_image(string_grid)
                frames.append(np.array(img))
            except Exception as e:
                # fallback color map
                h, w = frame.shape
                rgb_frame = np.zeros((h, w, 3), dtype=np.uint8)
                rgb_frame[frame == LABELS['water']] = [28, 107, 183]
                rgb_frame[frame == LABELS['forest']] = [34, 139, 34]
                rgb_frame[frame == LABELS['structure']] = [192, 192, 192]
                rgb_frame[frame == LABELS['fire']] = [255, 165, 0]
                rgb_frame[frame == LABELS['burnt']] = [64, 64, 64]
                rgb_frame[frame == LABELS['action']] = [255, 0, 255]
                frames.append(rgb_frame)

        if frames:
            try:
                imageio.mimsave(save_path + '.mp4', frames, fps=8)
                imageio.mimsave(save_path + '.gif', frames[::3], fps=3, loop=0)
                print("Video saved successfully!")
                return save_path + ".gif"
            except Exception as e:
                print(f"Error saving video: {e}")
                return None
    else:
        print("No frames captured! Check save_frames=True in env")
    return None


# ---------------- Training ----------------

def train(args: Args):
    run_name = f"{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb
        wandb.login()
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    print(f"Device: {device}, Episode length: {args.episode_length}")

    map_data = np.load(args.map_path, allow_pickle=True)
    class_map = {'water': 0, 'plant': 1, 'human': 2, 'fire': 3, 'burnt': 4}
    numerical_map = np.vectorize(lambda x: class_map.get(x, 1))(map_data)

    envs = gym.vector.SyncVectorEnv([make_env(numerical_map, args, args.seed, i) for i in range(args.num_envs)])

    video_env = None
    if args.save_videos:
        video_env = make_env(numerical_map, args, args.seed + 1000, 0, record_video=True)()
        os.makedirs("videos", exist_ok=True)

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    obs_shape = envs.single_observation_space.shape
    obs = torch.zeros((args.num_steps, args.num_envs) + obs_shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs)).to(device).long()
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=args.seed)
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    episode_rewards, episode_lengths = [], []

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        for step_idx in range(args.num_steps):
            global_step += args.num_envs
            obs[step_idx] = next_obs
            dones[step_idx] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step_idx] = value.flatten()

            actions[step_idx] = action
            logprobs[step_idx] = logprob

            next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step_idx] = torch.tensor(reward, dtype=torch.float32).to(device).view(-1)
            next_obs = torch.Tensor(next_obs).to(device)
            next_done = torch.Tensor(next_done).to(device)

            # ---------- Episodic Logging ----------
            # infos is a list of dicts
            for info in infos:
                if isinstance(info, dict) and "episode" in info:
                    ep_info = info["episode"]
                    r = float(ep_info["r"])
                    l = int(ep_info["l"])
                    print(f"Episode finished: return={r}, length={l}")
                    fires_ext = int(ep_info.get("total_fires_extinguished", 0))
                    remaining_fire = int(ep_info.get("fire_count", 0))
                    episode_rewards.append(r)
                    episode_lengths.append(l)
                    print(f"global_step={global_step}, episodic_return={r}, length={l}, "
                        f"fires_ext={fires_ext}, remaining_fire={remaining_fire}")
                    if args.track:
                        import wandb
                        wandb.log({
                            "charts/episodic_return": r,
                            "charts/episodic_length": l,
                            "charts/total_fires_extinguished": fires_ext,
                            "charts/final_fire_count": remaining_fire,
                        }, step=global_step)


        # ---------- GAE ----------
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

        # ---------- Flatten ----------
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # ---------- PPO Update ----------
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

                mb_adv = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_max = torch.max(v_loss_unclipped, (v_clipped - b_returns[mb_inds]) ** 2)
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

        # ---------- Diagnostics ----------
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        if args.track:
            wandb.log({
                "charts/learning_rate": optimizer.param_groups[0]["lr"],
                "losses/value_loss": float(v_loss.item()),
                "losses/policy_loss": float(pg_loss.item()),
                "losses/entropy": float(entropy_loss.item()),
                "losses/old_approx_kl": float(old_approx_kl.item()),
                "losses/approx_kl": float(approx_kl.item()),
                "losses/clipfrac": float(np.mean(clipfracs)),
                "losses/explained_variance": float(explained_var),
                "charts/SPS": int(global_step / (time.time() - start_time)),
            }, step=global_step)

        print(f"Iteration {iteration}/{args.num_iterations}, SPS: {int(global_step / (time.time() - start_time))}")

        # ---------- Save video ----------
        if args.save_videos and video_env is not None and iteration % args.video_freq == 0:
            print(f"\n{'='*50}\nSaving video at iteration {iteration}\n{'='*50}")
            video_path = f"videos/{run_name}_iter{iteration}"
            gif_path = save_episode_video(video_env, agent, device, video_path)
            if gif_path and args.track:
                wandb.log({"videos/agent_behavior": wandb.Video(gif_path, fps=3, format="gif")}, step=global_step)
            print(f"{'='*50}\n")

    # ---------- Save model ----------
    os.makedirs("models", exist_ok=True)
    model_path = f"models/{run_name}.pth"
    torch.save(agent.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    if episode_rewards:
        print(f"\nTraining complete! Avg return: {np.mean(episode_rewards)}, "
              f"Avg length: {np.mean(episode_lengths)}")

    envs.close()
    if video_env is not None:
        video_env.close()
    if args.track:
        wandb.finish()


if __name__ == "__main__":
    args = Args(map_path="map.npy", episode_length=512)
    train(args)
