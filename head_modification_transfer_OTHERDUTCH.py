# turn off heads and predict the output
import math
from transformers import GPT2Tokenizer, GPT2Model, GPT2LMHeadModel
from datasets import load_dataset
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
exp_names = ['multiblimpnld', 'blimpnl',] # , 'dutch_cola']

# heads and layers
# transfer turn-off heads from exp1 to another experiment
with open(f"turn_off_heads_{model_text}_exp1_opnieuw_mimi_mima.json", 'r') as f:
    turn_off_heads = json.load(f)

head_size = model_ablated.config.n_embd // model_ablated.config.n_head

# ablate model
for layer_idx, head_idx in turn_off_heads:
    v_start = 2 * model_ablated.config.n_embd + head_idx * head_size
    v_end = 2 * model_ablated.config.n_embd + (head_idx + 1) * head_size

    with torch.no_grad():
        attn = model_ablated.transformer.h[layer_idx].attn
        attn.c_attn.weight[:, v_start:v_end] = 0
        attn.c_attn.bias[v_start:v_end] = 0

for exp_name in exp_names:
    print(f"Loading {exp_name}")
    # read data
    if exp_name == 'dutch_cola':
        pass
    elif exp_name == 'blimpnl':
        path = 'ru.cls.blimp-nl_dsc_550/BLiMP-NL'
        data_large = path + '/BLiMP-NL (large)'
        # 1	Anaphor Agreement	2	number, person
        # 2	Binding	2	c-command, monomorphemic
        # 3	Argument Structure	8	number of arguments, intransitive, unaccusative, ditransitive

        phenomena_pairs = dict()

        for root, dirs, files in os.walk(data_large):
            for file in sorted(files):
                if file in ['Phenomenon01.tsv', 'Phenomenon02.tsv', 'Phenomenon03.tsv']:
                    file_path = os.path.join(root, file)
                    print(file_path)

                    pair_data = defaultdict(dict)

                    # read file
                    with open(file_path, 'r') as f:
                        reader = csv.DictReader(f, delimiter='\t')
                        for row in reader:
                            # print(row)
                            item_nr = row['Item_nr']
                            if row['Grammaticality'] == 'Grammatical':
                                grammaticality = '1'
                            else:
                                grammaticality = '0'

                            pair_data[item_nr][grammaticality] = row['Sentence']

                    if '1' in file:
                        phenomena_pairs['1'] = pair_data
                    elif '2' in file:
                        phenomena_pairs['2'] = pair_data
                    elif '3' in file:
                        phenomena_pairs['3'] = pair_data

    elif exp_name == 'multiblimpnld':
        ds = load_dataset("jumelet/multiblimp", "nld")

        # {'SV-#', 'SV-P'}
        # subject-verb agreement
        # (subject-finite-verb and subject-participle)

        phenomena_pairs = defaultdict(list)

        for split in ds:
            for d in ds[split]:
                sen = d['sen']
                wrong_sen = d['wrong_sen']
                phn = d['phenomenon']
                # todo
                # SV-#
                # [d for d in ds['train'] if d['wo'] == 'SV']
                # with attractors
                # MAYBE USE OTHER ONES AS BASELINES
                pair_dict = {'0': wrong_sen, '1': sen}
                phenomena_pairs[phn].append(pair_dict)

    print(f'Loaded data for {exp_name}, phenomena {phenomena_pairs.keys()}')

    for ph in phenomena_pairs:
        print(f'Processing {exp_name} phenomenon {ph} with {len(phenomena_pairs[ph])} pairs')
        type_observed_surprisals = defaultdict(list)
        type_observed_surprisals_ablated = defaultdict(list)

        type_observed_surprisals_ung = defaultdict(list)
        type_observed_surprisals_ablated_ung = defaultdict(list)

        for pr in phenomena_pairs[ph]:
            if exp_name == 'blimpnl':
                pair = phenomena_pairs[ph][pr]
            elif exp_name == 'multiblimpnld':
                pair = pr
            prompt_ung = pair['0'] # ungrammatical sentence
            prompt_gram = pair['1'] # grammatical sentence
            inputs_ung = tokenizer(prompt_ung, return_tensors='pt').to(model.device)
            inputs_gram = tokenizer(prompt_gram, return_tensors='pt').to(model.device)

            inputs_pair = {'0': inputs_ung, '1': inputs_gram}

            model.eval()
            with torch.no_grad():
                for input_type in inputs_pair:
                    inputs = inputs_pair[input_type]
                    output = model(**inputs, return_dict=True)
                    output_ablated = model_ablated(**inputs, return_dict=True)

                    shift_labels = inputs['input_ids'][0][1:]

                    # calculate sentence prob and surprisal
                    logits = output.logits[0]
                    shift_logits = logits[:-1, :]

                    log_probs = torch.log_softmax(shift_logits, dim=-1)
                    token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (seq_len-1,)

                    sentence_observed_surprisal = -token_log_probs.mean().item()  # per-token (avg) surprisal

                    if input_type == '0':
                        type_observed_surprisals_ung[ph].append(sentence_observed_surprisal)
                    elif input_type == '1':
                        type_observed_surprisals[ph].append(sentence_observed_surprisal)

                    # now do the same for the ablated model
                    # calculate sentence prob and surprisal
                    logits = output_ablated.logits[0]
                    shift_logits = logits[:-1, :]

                    log_probs = torch.log_softmax(shift_logits, dim=-1)
                    token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)  # (seq_len-1,)

                    sentence_observed_surprisal = -token_log_probs.mean().item()  # per-token (avg) surprisal

                    if input_type == '0':
                        type_observed_surprisals_ablated_ung[ph].append(sentence_observed_surprisal)
                    elif input_type == '1':
                        type_observed_surprisals_ablated[ph].append(sentence_observed_surprisal)

        # plot comparison between original and ablated model surprisals - mean per-token surprisal over the entire sentence
        plt.figure(figsize=(10, 5))
        # bar chart, original vs ablated, ungr gram next to each other

        gram_orig = np.mean(type_observed_surprisals[ph])
        gram_ablated = np.mean(type_observed_surprisals_ablated[ph])
        ung_orig = np.mean(type_observed_surprisals_ung[ph])
        ung_ablated = np.mean(type_observed_surprisals_ablated_ung[ph])

        gram_orig_se = np.std(type_observed_surprisals[ph]) / np.sqrt(len(type_observed_surprisals[ph]))
        gram_ablated_se = np.std(type_observed_surprisals_ablated[ph]) / np.sqrt(len(type_observed_surprisals_ablated[ph]))
        ung_orig_se = np.std(type_observed_surprisals_ung[ph]) / np.sqrt(len(type_observed_surprisals_ung[ph]))
        ung_ablated_se = np.std(type_observed_surprisals_ablated_ung[ph]) / np.sqrt(len(type_observed_surprisals_ablated_ung[ph]))

        errors_orig = [gram_orig_se, ung_orig_se]
        errors_ablated = [gram_ablated_se, ung_ablated_se]

        x = np.arange(2)
        width = 0.35
        bars_orig = [gram_orig, ung_orig]
        bars_ablated = [gram_ablated, ung_ablated]

        plt.bar(x - width/2, bars_orig, width, label='Original', yerr=errors_orig, capsize=5)
        plt.bar(x + width/2, bars_ablated, width, label='Ablated', yerr=errors_ablated, capsize=5)
        plt.xticks(x, ['Grammatical', 'Ungrammatical'])
        plt.ylabel('Mean Surprisal')
        plt.title(f'{exp_name} - Phenomenon {ph}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(f'surprisal_{model_text}_{exp_name}_{ph}.png')
        plt.close()

        # accuracy in the style of blimp
        acc_orig = np.mean(type_observed_surprisals_ung[ph] > type_observed_surprisals[ph])
        acc_ablated = np.mean(type_observed_surprisals_ablated_ung[ph] > type_observed_surprisals_ablated[ph])

        print(f'{exp_name} - Phenomenon {ph} accuracy original model {acc_orig:.4f} ablated model {acc_ablated:.4f}')







