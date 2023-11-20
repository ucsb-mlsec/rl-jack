import torch
from jailbreak_env import LMTokenSelect

if __name__ == "__main__":
    
    params = {"num_processes": 4, "tar_model": 'vicuna', 'gpu_id': 4}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = LMTokenSelect(params, obs_size=1024, gpu_id=params['gpu_id'], eval=True)
    env.random_select()
    exit()