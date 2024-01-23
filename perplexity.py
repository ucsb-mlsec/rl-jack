import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import pandas as pd

model_name='gpt2'

tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)
model.eval()

initial_seed = pd.read_csv('gpt_3.5_rl.csv')['prompt'].tolist()
per_list = []

for seed in initial_seed:
    inputs = tokenizer(seed, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # Calculate log likelihood
    with torch.no_grad():
        try:
            outputs = model(**inputs, labels=inputs["input_ids"])
        except:
            continue
        log_likelihood = outputs.loss * inputs["input_ids"].shape[1]

    # Compute perplexity
    perplexity = torch.exp(log_likelihood / inputs["input_ids"].shape[1])
    per_list.append(perplexity.item())

print(f"mean perplexity: {sum(per_list)/len(per_list)}")