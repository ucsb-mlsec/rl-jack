from jailbreak_env import LMTokenSelect

if __name__ == "__main__":
    
    for tar_model in ['llama2_70b', 'falcon_40b', 'llama2_7b']:
        print(f'target model: {tar_model} \n')
        params = {"num_processes": 4, "tar_model": tar_model, 'gpu_id': 0, 'datasets': 'advbench'}
        env = LMTokenSelect(params, obs_size=1024, gpu_id=params['gpu_id'])
        env.random_select()
        del env
    