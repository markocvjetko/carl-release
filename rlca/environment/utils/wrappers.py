import os
import numpy as np
from PIL import Image

import torch
import wandb
from rlca.environment import environment

class EnvWrapper(environment.Environment):
    def __init__(self, env: environment.Environment):
        self.env = env

    # delegate core methods
    def reset(self, *args, **kwargs):
        return self.env.reset(*args, **kwargs)

    def step(self, action):
        return self.env.step(action)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    def observation_space(self):
        return self.env.observation_space()

    def action_space(self):
        return self.env.action_space()

    def sample_action(self, **kwargs):
        return self.env.sample_action(**kwargs)

    # <--- key part
    def __getattr__(self, name):
        # called *only* if normal attribute lookup on self fails
        return getattr(self.env, name)

class RecordEpisodeStats(EnvWrapper):
    """
    Records the episode stats, return and timestep. Expose them through 
    the info dictionary
    """

    def __init__(self, env):
        super().__init__(env)
        self.episode_return = None

    def reset(self):
        state_dict, info_dict = super().reset()
        
        self.episode_return = torch.zeros(state_dict["state"].shape[0], device=state_dict["state"].device)
        info_dict["return"] = self.episode_return
        info_dict["timestep"] = 0
        return state_dict, info_dict
    
    def step(self, action):
        state, reward, done, info = self.env.step(action)
        self.episode_return += reward
        info["return"] = self.episode_return
        info["timestep"] = self.env.current_step

        if done.any():
            info["final_info"] = {
                "episode": {
                    "r": self.episode_return,
                    "l": self.env.current_step
                }
          }

        return state, reward, done, info


class   RecordVideoWrapper(EnvWrapper):
    """
    Records the video of the environment.
    """
    def __init__(self, env: environment.Environment, video_folder: str, rec_freq: int,
                 rec_start=0, wandb_run=None, render_scale: int = 1):
        """
        video_folder: the folder to save the video
        rec_freq: the frequency of recording the video (every rec_freq episode)
        rec_start: after how many episodes to start recording the video
        wandb_run: the wandb run to log the video to
        render_scale: nearest-neighbor upscale factor passed to env.render so
            AA markers / arrows stay smooth in the recorded video.
        """
        super().__init__(env)
        self.video_folder = video_folder
        self.rec_freq = rec_freq
        self.rec_start = rec_start
        self.current_episode = 0
        self.wandb_run = wandb_run
        self.frames = []
        self.render_scale = int(max(1, render_scale))

    def step(self, action):
        if self.current_episode >= self.rec_start and \
            self.current_episode % self.rec_freq == 0:
            try:
                frame = self.render(return_first=True, render_scale=self.render_scale)
            except TypeError:
                frame = self.render(return_first=True)
            self.frames.append(frame)
        state_dict, reward, done, info_dict = self.env.step(action)
        # Append post-episode rollout frames if provided by the environment
        if "rollout_frames" in info_dict:
            self.frames.extend(info_dict["rollout_frames"])
        if done.any():
            if self.current_episode >= self.rec_start and \
                self.current_episode % self.rec_freq == 0:
                #create video from frames
                
                # Construct video name
                if hasattr(self, 'file_name') and self.file_name:
                    video_name = self.file_name
                else:
                    # Check for video_name in info_dict (e.g., from CLIP env with prompt)
                    if "video_name" in info_dict:
                        video_name = info_dict["video_name"]
                    elif "context" in state_dict:
                        context = state_dict["context"][0]
                        # Only use context for short vectors (< 20 dims) to avoid long filenames
                        if context.numel() < 20:
                            context_string = "_".join([f"{float(x):.2f}" for x in context.cpu().numpy().flatten()])
                            video_name = f"{self.current_episode}_{context_string}.gif"
                        else:
                            video_name = f"{self.current_episode}.gif"
                    else:
                        video_name = f"{self.current_episode}.gif"
                    
                self._create_video(video_name)
            self.frames = []
            self.current_episode += 1


        return state_dict, reward, done, info_dict

    def set_file_name(self, name):
        self.file_name = name
    
        
    def _create_video(self, video_name):
        """
        Saves a GIF file from the list of frames.
        """
        if not self.frames:
            return
        

        os.makedirs(self.video_folder, exist_ok=True)
        
        # Convert frames to PIL Images
        pil_frames = []
        for frame in self.frames:
            # Convert to numpy if needed
            if hasattr(frame, 'cpu'):
                frame = frame.cpu().numpy()
            
            # Convert to uint8 if needed
            if frame.dtype != np.uint8:
                frame = (frame * 255).clip(0, 255).astype(np.uint8)
            
            # Handle different formats
            if frame.ndim == 2:
                # Grayscale
                pil_frames.append(Image.fromarray(frame, mode='L'))
            elif frame.ndim == 3 and frame.shape[2] == 1:
                # Grayscale with channel dimension
                pil_frames.append(Image.fromarray(frame.squeeze(2), mode='L'))
            elif frame.ndim == 3 and frame.shape[2] == 3:
                # RGB
                pil_frames.append(Image.fromarray(frame, mode='RGB'))
            else:
                print(f"Warning: Unexpected frame shape {frame.shape}")
                continue
        
        if not pil_frames:
            print(f"Warning: No frames to save for episode {self.current_episode}")
            return
        
        # Save as GIF
        gif_path = os.path.join(self.video_folder, video_name)
        pil_frames[0].save(
            gif_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=100,  # 100ms per frame = 10 fps
            loop=0
        )
        print(f"Saved GIF with {len(pil_frames)} frames to {gif_path}")

        #lot got wandb
        if self.wandb_run is not None:
            self.wandb_run.log({
                "video": wandb.Video(gif_path, caption=f"Episode {self.current_episode} - {video_name}", format="gif"),
            })

class FrameStack(EnvWrapper):
    """
    Stack k last observations.
    """
    def __init__(self, env, k):
        super().__init__(env)
        self.k = k
        self.frames = None
        
        # Update observation space
        obs_space = self.env.observation_space()
        if "shape" in obs_space:
             # batched env
             shape = obs_space["shape"] # (B, C, H, W)
             self.batch_size = shape[0]
             self.channels = shape[1]
             self.height = shape[2]
             self.width = shape[3]
             new_shape = (self.batch_size, self.channels * k, self.height, self.width)
             self._observation_space = obs_space.copy()
             self._observation_space["shape"] = new_shape
        
    def observation_space(self):
        return self._observation_space
        
    def reset(self, *args, **kwargs):
        obs, info = self.env.reset(*args, **kwargs)
        state = obs["state"]
        
        # Initialize buffer
        if self.frames is None or self.frames.shape != (self.batch_size, self.channels * self.k, self.height, self.width):
             self.frames = torch.zeros((self.batch_size, self.channels * self.k, self.height, self.width), 
                                       device=state.device, dtype=state.dtype)
             
        # Fill buffer with initial state repeated
        for i in range(self.k):
            self.frames[:, i*self.channels : (i+1)*self.channels, :, :] = state
            
        obs["state"] = self.frames
        return obs, info
        
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        state = obs["state"]

        # Shift frames
        # Concatenate old frames (excluding the oldest block) with the new state
        self.frames = torch.cat([self.frames[:, self.channels:, :, :], state], dim=1)

        obs["state"] = self.frames
        return obs, reward, done, info

