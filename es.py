import os
os.environ['CUDA_VISIBLE_DEVICES'] = "3,4,5,6,7"
import numpy as np
import torch
import torch.optim as optim
from copy import deepcopy

from joblib import delayed

class OpenAiES:
    def __init__(self, model, learning_rate, noise_std, optimizer, \
                    noise_decay=1.0, lr_decay=1.0, decay_step=50, norm_rewards=True):
        self.model = model
        
        self._lr = learning_rate
        self._noise_std = noise_std
        
        self.noise_decay = noise_decay
        self.lr_decay = lr_decay
        self.decay_step = decay_step

        self.norm_rewards = norm_rewards

        self._population = None
        self._count = 0
        
        self.optimizer = optimizer

    @property
    def noise_std(self):
        step_decay = np.power(self.noise_decay, np.floor((1 + self._count) / self.decay_step))

        return self._noise_std * step_decay

    @property
    def lr(self):
        step_decay = np.power(self.lr_decay, np.floor((1 + self._count) / self.decay_step))

        return self._lr * step_decay

    def generate_population(self, npop=50):
        self._population = []

        for _ in range(npop):
            new_model = deepcopy(self.model)
            new_model.E = []

            with torch.no_grad():
                for _, param in new_model.named_parameters():
                    if param.requires_grad:
                        noise = torch.randn(param.shape).to(param.device)
                        new_model.E.append(noise)
                        param.data = param.data + self.noise_std * noise
            
            self._population.append(new_model)

        return self._population
    
    def generate_mirror_population(self, npop):
        self._population = []
        
        for _ in range(npop//2):
            new_model = deepcopy(self.model)
            new_model.E = []
            
            neg_new_model = deepcopy(self.model)
            neg_new_model.E = []

            with torch.no_grad():
                for (_, param), (_, neg_param) in zip(new_model.named_parameters(), neg_new_model.named_parameters()):
                    if param.requires_grad:
                        noise = torch.randn(param.shape).to(param.device)
                        new_model.E.append(noise)
                        param.data = param.data + self.noise_std * noise
                        
                        neg_noise = noise * (-1)
                        neg_new_model.E.append(neg_noise)
                        neg_param.data = neg_param.data + self.noise_std * neg_noise
                        
            self._population.append(new_model)
            self._population.append(neg_new_model)
        
        return self._population    
            
    def update_population(self, rewards):
        if self._population is None:
            raise ValueError("populations is none, generate & eval it first")

        # z-normalization (?) - works better, but slower
        if self.norm_rewards:
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        self.optimizer.zero_grad()
        
        for i, (_, param) in enumerate(self.model.named_parameters()):
            if param.requires_grad:
                param_updates = torch.zeros_like(param)
                for j, model in enumerate(self._population):
                    param_updates += (model.E[i] * rewards[j])
                param_updates *= 1/(len(rewards) * self.noise_std)
                param.grad = param_updates
                
        self.optimizer.step()  

    def get_model(self):
        return self.model

class RolloutStorageES(object):
    def __init__(self, num_steps, num_processes):
        self.value_preds = torch.zeros(num_steps + 1, num_processes, 1)
        self.rewards = torch.zeros(num_steps, num_processes, 1)
        self.returns = torch.zeros(num_steps + 1, num_processes, 1)
        self.masks = torch.ones(num_steps + 1, num_processes, 1)
        self.bad_masks = torch.ones(num_steps + 1, num_processes, 1)
        self.step = 0
        
    def insert(self, value_preds, rewards, masks, bad_masks):
        self.value_preds[self.step].copy_(value_preds)
        self.rewards[self.step].copy_(rewards)
        self.masks[self.step + 1].copy_(masks)
        self.bad_masks[self.step + 1].copy_(bad_masks)
        self.step += 1
        
    def to(self, device):
        self.rewards = self.rewards.to(device)
        self.value_preds = self.value_preds.to(device)
        self.returns = self.returns.to(device)
        self.masks = self.masks.to(device)
        self.bad_masks = self.bad_masks.to(device)

    def compute_returns(self,
                        next_value,
                        gamma,
                        gae_lambda):
        self.value_preds[-1] = next_value
        gae = 0
        for step in reversed(range(self.rewards.size(0))):
            delta = self.rewards[step] + gamma * self.value_preds[
                step + 1] * self.masks[step +
                                        1] - self.value_preds[step]
            gae = delta + gamma * gae_lambda * self.masks[step +
                                                            1] * gae
            gae = gae * self.bad_masks[step + 1]
            self.returns[step] = gae + self.value_preds[step]
           
def eval_policy(policy, central_policy, envs, num_processes, device, use_adv=False, normalize_obs=True, in_es_train=True):
    total_reward = torch.zeros((4,1))
    obs = envs.reset()
    
    actions = torch.zeros(4,4,1).to(device)
    if in_es_train:
        done=False
        while not done:
            for idx, p in enumerate(policy):
                with torch.no_grad():
                    _, action, _, _ = p.act(
                        obs[idx],
                        None,
                        None,
                        deterministic=True)
                actions[idx] = action
                
            obs, reward, dones, infos = envs.step(actions)
            if normalize_obs:
                central_policy.base.normalizer.update_stats(obs)
            
            reward = reward.squeeze()
            for idx in range(4):
                total_reward[idx] += reward[idx].mean()
            if isinstance(dones[0], np.ndarray):
                dones = dones[0]

            done = dones[0]
            
        return total_reward
    
    else:
        eval_episode_rewards = []
        while len(eval_episode_rewards) < 5:
            with torch.no_grad():
                _, action, _, _ = policy.act(
                    obs,
                    None,
                    None,
                    deterministic=True)
            obs, _, dones, infos = envs.step(action)
            if isinstance(dones[0], np.ndarray):
                dones = dones[0]
         
            if dones[0]:
                total_rew = []
                for info in infos:
                    total_rew.append(info['episode_r'])
                eval_episode_rewards.append(np.mean(total_rew))
                # eval_episode_rewards.append(infos[0]['episode_r'])
                
        mean_rew = np.mean(eval_episode_rewards)
        print(" Evaluation using {} episodes: mean reward {:.5f}\n".format(
        len(eval_episode_rewards), mean_rew))
        
        return mean_rew
        
eval_policy_delayed = delayed(eval_policy)

if __name__ == "__main__":
    
    from a2c_ppo_acktr.model import Policy
    from jailbreak_env import LMTokenSelect
    
    params = {"num_processes": 4, "tar_model": 'vicuna', 'gpu_id': 4}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = LMTokenSelect(params, obs_size=1024, gpu_id=params['gpu_id'])

    obs_size=1024
    num_blocks = int(env.observation_space.shape[0]/obs_size)
    actor_critic = Policy(
        env.observation_space.shape,
        env.action_space,
        True,
        device,
        num_blocks,
        base_kwargs={'recurrent': False,
            'hidden_size': 1024})
    
    for name, param in actor_critic.named_parameters():
        print(param.requires_grad)
        if param.requires_grad:
            print(param.shape)
    
    optimizer = optim.Adam(actor_critic.parameters(), lr=6e-4, eps=1e-5, maximize=True)        
    evo_strategy = OpenAiES(
        model=actor_critic, 
        learning_rate=6e-4, 
        noise_std=0.1,
        optimizer=optimizer,
        noise_decay=1.0,
        lr_decay=1.0,
        decay_step=50
    )
    for _ in range(10):
        population = evo_strategy.generate_population()
        rewards = np.random.randint(5, size=(50,))
        evo_strategy.update_population(rewards)
    
