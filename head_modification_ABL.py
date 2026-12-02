# turn off heads and predict the output
import math
from transformers import GPT2Tokenizer, GPT2Model, GPT2LMHeadModel
import torch
from PIL import Image
import requests
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
import json
import csv
import numpy as np
import os
from scipy.stats import spearmanr, pearsonr
from matplotlib import pyplot as plt
from scipy.stats import entropy

import pandas as pd


model_name = 'yhavinga/gpt2-medium-dutch'
# model_name = 'yhavinga/gpt2-large-dutch'
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name, output_attentions=True, output_hidden_states=True)
model.eval()

model_ablated = GPT2LMHeadModel.from_pretrained(model_name, output_attentions=True, output_hidden_states=True)
model_ablated.eval()

model_text = model_name.replace("/", "_")
exp_name = 'exp1_opnieuw'
file_attention_entropy = f"{model_text}/attention_entropy_critical_{model_text}_{exp_name}.csv"

# attention entropy
df_attention_entropy = pd.read_csv(file_attention_entropy)
unique_stim_types = df_attention_entropy['Stimulus Type'].unique()
attention_data = defaultdict(list)

# attention entropy, but separate heads
heads_data = defaultdict(list)
for stim_type in unique_stim_types:
    for layer in df_attention_entropy['Layer'].unique():
        for head in df_attention_entropy['Head'].unique():
            mean_attention_entropy = df_attention_entropy[
                (df_attention_entropy['Stimulus Type'] == stim_type) & (df_attention_entropy['Layer'] == layer) & (
                            df_attention_entropy['Head'] == head)]['Attention Entropy'].mean()
            std_attention_entropy = df_attention_entropy[
                (df_attention_entropy['Stimulus Type'] == stim_type) & (df_attention_entropy['Layer'] == layer) & (
                            df_attention_entropy['Head'] == head)]['Attention Entropy'].std()
            heads_data[model_name].append(
                {'stim_type': stim_type, 'layer': layer, 'head': head, 'mean_attention_entropy': mean_attention_entropy,
                 'std_attention_entropy': std_attention_entropy})

# for MIMI and MIMA find the most diverging heads based on attention entropy and turn them off
heads_mimi = []
heads_mima = []

for data in heads_data[model_name]:
    if data['stim_type'] == 'MI_MI':
        heads_mimi.append((data['layer'], data['head'], data['mean_attention_entropy']))
    elif data['stim_type'] == 'MI_MA':
        heads_mima.append((data['layer'], data['head'], data['mean_attention_entropy']))

# calculate diffs between MIMI and MIMA attention entropy and find the heads with the largest differences
diffs = []
for head_mimi in heads_mimi:
    for head_mima in heads_mima:
        if head_mimi[0] == head_mima[0] and head_mimi[1] == head_mima[1]:  # same layer and head
            diff = head_mimi[2] - head_mima[2]  # absolute difference in mean attention entropy
            diffs.append((head_mimi[0], head_mimi[1], diff))

# sort diffs and select the top 5 min and max differences
diffs_sorted = sorted(diffs, key=lambda x: abs(x[2]), reverse=True)
top_diffs = diffs_sorted[:25]
# heads and layers
turn_off_heads = [(layer, head) for layer, head, diff in top_diffs]
# save turn_off_heads to a json file for later use
with open(f"turn_off_heads_{model_text}_{exp_name}_mimi_mima.json", 'w') as f:
    dump_obj = [(int(layer), int(head)) for layer, head in turn_off_heads]
    json.dump(dump_obj, f)

head_size = model_ablated.config.n_embd // model_ablated.config.n_head

# ablate model
for layer_idx, head_idx in turn_off_heads:
    v_start = 2 * model_ablated.config.n_embd + head_idx * head_size
    v_end = 2 * model_ablated.config.n_embd + (head_idx + 1) * head_size

    with torch.no_grad():
        attn = model_ablated.transformer.h[layer_idx].attn
        attn.c_attn.weight[:, v_start:v_end] = 0
        attn.c_attn.bias[v_start:v_end] = 0

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'}

for exp_name in exp_file_dict:

    exp_file = exp_file_dict[exp_name]
    print(f"Processing experiment: {exp_name} with file {exp_file}")

    if '_too_' in exp_file:
        critical_prefix = tokenizer.encode(' ook', add_special_tokens=False)
        # critical_prefix2 = tokenizer.encode(' ook een')
        # ook een: only 2 quartets in too_exp1
    else:
        critical_prefix = tokenizer.encode(' opnieuw een', add_special_tokens=False)

    quartets = defaultdict(dict)

    with open(exp_file, 'r') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)  # Skip the header row
        for row in reader:
            # print(row)
            id = row[1]
            stim_type = row[2]
            if stim_type == 'FILL':
                continue
            text = row[3]
            text = text.replace('\n', ' ')

            if '_too_' in exp_file and 'ook een' in text:
                #print(f"  Skipping {stim_type} for EXP-TOO {id} because it contains 'ook een' NOT JUST OOK")
                continue

            quartets[id][stim_type] = text

    type_observed_surprisals = defaultdict(dict)
    type_observed_surprisals_ablated = defaultdict(dict)

    count_qs = 0

    for q in quartets:
        print(f"Quartet/Octet {q}")
        count_qs += 1
        for stim_type in quartets[q]:
            # prepare the model input
            prompt = quartets[q][stim_type]

            inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

            model.eval()
            with torch.no_grad():
                output = model(**inputs, output_hidden_states=True, output_attentions=True, return_dict=True)
                output_ablated = model_ablated(**inputs, output_hidden_states=True, output_attentions=True, return_dict=True)

                # find the position of the critical word in the input ids
                # this is the position where we will PREDICT the critical word
                # so we want to see what happens after 'een'
                critical_pos = None
                for i in range(len(inputs.input_ids[0]) - len(critical_prefix) + 1):
                    if (inputs.input_ids[0][i:i + len(critical_prefix)] == torch.tensor(critical_prefix)).all():
                        critical_pos = i + len(critical_prefix) - 1
                        # word after critical
                        critical_pos_spill = i + len(critical_prefix)
                        break

                # use output.logits at the critical position
                # to get the logit values for the critical word
                # this is equivalent to logit lens above at layer -1
                critical_logits = output.logits[0, critical_pos]
                # word that actually comes after 'opnieuw een' in the text
                word_observed_id = inputs['input_ids'][0][critical_pos + 1].item()
                word_observed = tokenizer.decode([word_observed_id])
                # is this the same as the word in the sentence? or the first subword
                # print('word observed', word_observed)
                # print(f"  Observed critical word: '{word_observed}'")
                word_observed_prob = torch.softmax(critical_logits, dim=-1)[word_observed_id].item()
                word_observed_surprisal = -torch.log(torch.tensor(word_observed_prob) + 1e-10).item()
                # print(f"  Observed critical word probability: {word_observed_prob:.4f}")
                type_observed_surprisals[stim_type][q] = word_observed_surprisal

                # now do the same for the ablated model
                critical_logits_ablated = output_ablated.logits[0, critical_pos]
                word_observed_prob_ablated = torch.softmax(critical_logits_ablated, dim=-1)[word_observed_id].item()
                word_observed_surprisal_ablated = -torch.log(torch.tensor(word_observed_prob_ablated) + 1e-10).item()
                type_observed_surprisals_ablated[stim_type][q] = word_observed_surprisal_ablated

# save the observed surprisal values for the critical word in a csv file for later analysis
with open(f'observed_surprisals_{model_text}_{exp_name}_ORIGINAL.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Stimulus Type', 'Set ID', 'Observed Surprisal'])
    for stim_type in type_observed_surprisals:
        for quartet_id in type_observed_surprisals[stim_type]:
            surprisal_value = type_observed_surprisals[stim_type][quartet_id]
            writer.writerow([stim_type, quartet_id, surprisal_value])

with open(f'observed_surprisals_{model_text}_{exp_name}_ABLATED.csv', 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Stimulus Type', 'Set ID', 'Observed Surprisal'])
    for stim_type in type_observed_surprisals_ablated:
        for quartet_id in type_observed_surprisals_ablated[stim_type]:
            surprisal_value = type_observed_surprisals_ablated[stim_type][quartet_id]
            writer.writerow([stim_type, quartet_id, surprisal_value])

# plot comparison between original and ablated model surprisals for the critical word per condition
plt.figure(figsize=(10, 5))
conditions = list(type_observed_surprisals.keys())
for condition in conditions:
    surprisals = []
    surprisals_ablated = []
    for q in type_observed_surprisals[condition]:
        surprisals.append(type_observed_surprisals[condition][q])
        surprisals_ablated.append(type_observed_surprisals_ablated[condition][q])
    plt.scatter(surprisals, surprisals_ablated, label=condition)
plt.plot([0, max(max(surprisals), max(surprisals_ablated))], [0, max(max(surprisals), max(surprisals_ablated))], 'k--')  # diagonal line
plt.xlabel('Original Model Surprisal')
plt.ylabel('Ablated Model Surprisal')
plt.title('Surprisal of Critical Word: Original vs Ablated Model')
plt.legend()
plt.savefig(f'surprisal_comparison_{model_text}_{exp_name}_orig_ablated.png', dpi=300, bbox_inches='tight')
plt.show()
