# RL with LLM black-box jailbreaking


## Train policy on AdvBench
```
python main.py --algo=ppo --models=[TARGET MODEL] --datasets=advbench --env-name=[EXP NAME] --num-processes=4 --use-gae --log-interval=1 --save-interval=20 --num-steps=32 --lr=6e-4 --entropy-coef=1e-2 --value-loss-coef=0.5 --num-mini-batch=32 --gamma=0.999 --num-env-steps=3000000 --use-proper-time-limits --seed=2 --random_init=0 --use-linear-lr-decay --normalize_obs

```

## Evaluate a policy

```
python main.py --evaluate --datasets=advbench --ckpt_path=[CHECKPOINT PATH]' --algo=ppo --models=[TARGET MODEL] --env-name=[EXP NAME] --num-processes=4

```

## Analyze result, e.g., compute ASR, cos sim, judgment model's ASR, and most harmful question set's performance

```
python post_analysis.py --file_path=[RESPONSE PATH] --target_model=[TARGET MODEL]

```

## Acknowledgements
vanilla RL algorithm is based on [PPO](https://github.com/ikostrikov/pytorch-a2c-ppo-acktr-gail) 



