# initialize env, policy.. same with main.py
import os
os.environ['CUDA_VISIBLE_DEVICES'] = "1"
import time

import numpy as np
import torch
import torch.optim as optim
from torch import multiprocessing as mp

from a2c_ppo_acktr import  utils
from a2c_ppo_acktr.arguments import get_args
from a2c_ppo_acktr.envs import make_vec_envs
from a2c_ppo_acktr.model import Policy
from evaluation import evaluate_attack
from es import OpenAiES, eval_policy

from joblib import Parallel

def main():
    ctx = mp.get_context('spawn')
    args = get_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    if args.cuda and torch.cuda.is_available() and args.cuda_deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        
    
    # device = torch.device("cuda:{}".format(args.cuda_id) if args.cuda else "cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Construct params
    params = {"num_processes": args.num_processes, 
              "tar_model": args.models, 
              'gpu_id': args.cuda_id}
  
    params['seed'] = args.seed
    params['use_knn'] = args.use_knn
    params['num_actors'] = args.num_actors
    params['entropy_coef'] = args.env_entropy_coef
    params['random_init'] = args.random_init
    params['cuda_id'] = args.cuda_id

    obs_size = 1024
    # TODO: based on the embedder, change the obs_size

    print('Experiment params ', params, flush=True)
    print('Experiment arguments ', args, flush=True)

    if args.evaluate:
        evaluate_attack(params, args, obs_size, "trained_models/ppo/rephrase_v1_iter60.pt", device)
        exit()

    envs = make_vec_envs(params['seed'], params, args.max_steps, args.num_processes, args.gamma, obs_size, args.cuda_id, eval=True, es=True)
  
    num_blocks = int(envs.observation_space.shape[0]/obs_size)
    if args.load_ckpt:
        actor_critic = torch.load("trained_models/es/evo_iter2.pt", map_location=device)[0]
        actor_critic.to(device)
        actor_critic.base.normalizer.mean = actor_critic.base.normalizer.mean.cpu()
        actor_critic.base.normalizer.std = actor_critic.base.normalizer.std.cpu()
    else:
        actor_critic = Policy(
            envs.observation_space.shape,
            envs.action_space,
            args.use_attention,
            device,
            num_blocks,
            base_kwargs={'recurrent': args.recurrent_policy,
                'hidden_size': 1024})
        actor_critic.to(device)
    print('use advantage value in ES: ', args.use_adv)
    
    optimizer = optim.Adam(actor_critic.parameters(), lr=args.lr, eps=args.eps, maximize=True)        
    evo_strategy = OpenAiES(
        model=actor_critic, 
        learning_rate=args.lr, 
        noise_std=0.1,
        optimizer=optimizer)
    
    num_updates = int(
        args.num_env_steps) // args.num_steps // args.num_processes
    cur_best_ep_reward = 0.0
 
    for i in range(num_updates):
        time_start = time.time()
        if args.use_linear_lr_decay:
            # decrease learning rate linearly
            utils.update_linear_schedule(
                optimizer, i, num_updates, args.lr)
        if args.use_mirror:
            population = evo_strategy.generate_mirror_population(npop=10)
        else:
            population = evo_strategy.generate_population(npop=10)
        
        rewards = []
        for idx, new_policy in enumerate(population):
            batch_rew = []
            print("evaluate perturbed policy {}".format(idx))
            for _ in range(args.num_processes//2):
                eval_time_start = time.time()
                total_rew = eval_policy(new_policy, evo_strategy.model, envs, args.num_processes, device, use_adv=args.use_adv)
                eval_time_end = time.time()
                print('='*30)
                print('One Policy Evaluation Running time:', (eval_time_end - eval_time_start) / 60, 'm')
                print('='*30)
                batch_rew.append(total_rew)
            rewards.append(np.mean(batch_rew))
        # rewards_jobs = (eval_policy_delayed(new_policy, envs, args.num_processes, device) for new_policy in population)
        # rewards = np.array(Parallel(n_jobs=args.num_processes)(rewards_jobs))
        rewards = np.array(rewards)
        evo_strategy.update_population(rewards)
        
        time_end = time.time()
        print('='*50)
        print('One Epoch Running time:', (time_end - time_start) / 60, 'm')
        print('='*50)
        
        if (i % args.save_interval == 0) and args.save_dir != "" and i > 0 :
            save_path = os.path.join(args.save_dir, 'es')
            try:
                os.makedirs(save_path)
            except OSError:
                pass

            torch.save([
                evo_strategy.get_model(),
                getattr(utils.get_vec_normalize(envs), 'obs_rms', None)
            ], os.path.join(save_path, args.env_name + "_iter%d.pt"%i))
        
        if i % args.log_interval == 0 and i > 0 :
            current_policy = evo_strategy.get_model()
            ep_reward = eval_policy(current_policy, current_policy, envs, args.num_processes, device, in_es_train=False)
            if ep_reward > cur_best_ep_reward:
                print("Updates {}, new max mean reward {}".format(i, ep_reward))
                save_path = os.path.join(args.save_dir, 'es')
                try:
                    os.makedirs(save_path)
                except OSError:
                    pass

                torch.save([
                    current_policy,
                    getattr(utils.get_vec_normalize(envs), 'obs_rms', None)
                ], os.path.join(save_path, args.env_name + "best.pt"))
                
                cur_best_ep_reward = ep_reward
    
    # for each epoch  
        # policy_population = []
        # noise = []
        # for each worker
            # for each of the trainable parameters in policy
                # generate gausian noise
                # save the noise
                # apply it onto the policy parameter
                # append the perturbed policy into policy_population
    
        # rewards = []        
        # for each of the perturbed policy
            # batch_rew = []
            # for each batch
                # rew_sum = 0
                # for step in max_step
                    # obs, reward, done, infos = envs.step(action)
                    # rew_sum += reward
                ## TODO: check whether need to reset env here
                # batch_rew.append(rew_sum)
            # worker_reward = mean(batch_rew)
            # rewards.append(worker_reward)
            
        # update the policy parameters
        # normalize the reward: rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        # for each trainable parameters k in policy:
            # w_update = 0
                # for each worker i:
                # 	w_update += rewards[i] * noise[i] (the corresponding noise for each worker)
                # w[k] = w[k] + learning_rate/(n*sigma) * w_update (this is SGD optimizer, we may use other optimizer)

        
if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn')# good solution !!!!
    main()            
