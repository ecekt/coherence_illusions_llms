import os
import torch
from transformers import AutoTokenizer, AutoModel, GPT2Tokenizer, GPTNeoForCausalLM, GPT2LMHeadModel
from matplotlib import pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import csv
from collections import defaultdict
from scipy.stats import ttest_rel, ttest_ind, entropy
from sklearn.metrics.pairwise import cosine_similarity
import json
import math


def energy_nonnegative(q, X, beta):
    N = torch.tensor(float(X.shape[0])) # number of keys
    M = X.norm(dim=-1).max() # max key norm
    return -torch.logsumexp(beta * X @ q, dim=0) / beta + 0.5 * (q ** 2).sum() + torch.log(N) / beta + M**2 / 2


def get_qkv_activations(model, inputs, layer_idx):
    """this is for the Dutch gpt2 models Extract Q, K, V activations for given text at layer."""
    hooks = {}

    def hook_fn(module, input, output):
        qr, ky, vl = output.split(output.shape[-1] // 3, dim=-1)
        hooks['q'] = qr.detach()
        hooks['k'] = ky.detach()
        hooks['v'] = vl.detach()

    attn = model.transformer.h[layer_idx].attn.c_attn
    handle = attn.register_forward_hook(hook_fn)

    with torch.no_grad():
        model(**inputs)

    handle.remove()

    return hooks['q'], hooks['k'], hooks['v']

###
# text = 'Ik heb een hond die graag speelt.'

apply_norm = False

selected_layer = -1 # right now only for plotting the final critical point logits
# and for extracting the hidden representation at the critical point

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv',}
                # 'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',
                # 'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                # 'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

for exp_name in exp_file_dict:

    exp_file = exp_file_dict[exp_name]
    print(f"Processing experiment: {exp_name} with file {exp_file}")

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

            # find 'opnieuw' in text and get what comes afterwards
            # opnieuw_een = 'opnieuw een'
            # assert opnieuw_een in text, f"'opnieuw een' not found in text: {text}"
            # opnieuw_index = text.index(opnieuw_een)
            # after_opnieuw = text[opnieuw_index + len(opnieuw_een):].strip()
            # critical_word = after_opnieuw.split()[0]  # Get the first word after 'opnieuw een'
            # print(f"Critical word {critical_word}")

    model_names = [#'yhavinga/gpt-neo-125M-dutch',
                   'yhavinga/gpt2-medium-dutch',
                   #'yhavinga/gpt2-large-dutch',
                   #'yhavinga/gpt-neo-1.3B-dutch',
                   #'GroNLP/gpt2-small-dutch'
                   ]

    # model_names = [model_names[1]] # for testing & debugging
    # yavinga
    # these use the cleaned dutch mc4 data, and processed
    # common crawl multilingual, by allenai
    # Sentences with less than 3 words are removed
    # Sentences with a word of more than 1000 characters are removed
    # Documents with less than 5 sentences are removed

    # gronlp models
    # gpt2-small-dutch-embeddings: Small model size with only retrained lexical embeddings.
    # gpt2-small-dutch: Small model size with retrained lexical embeddings and additional fine-tuning of the full model. (Recommended)
    # gpt2-medium-dutch-embeddings: Medium model size with only retrained lexical embeddings.


    for model_name in model_names:
        model_text = '_'.join(model_name.split('/'))
        print(f"Processing model: {model_name}")
        if not os.path.exists(model_text + '_hiddenrep_criticalnext'):
            os.makedirs(model_text + '_hiddenrep_criticalnext')
        # else:
        #     # remove contents to generate new plots
        #     for fl in os.listdir(model_text):
        #         os.remove(os.path.join(model_text, fl))

        if 'gpt-neo' in model_name:
            print(f"Loading model {model_name}...")
            tokenizer = GPT2Tokenizer.from_pretrained(model_name)
            model = GPTNeoForCausalLM.from_pretrained(model_name)
        elif 'yhavinga/gpt2' in model_name:
            print(f"Loading model {model_name}...")
            tokenizer = GPT2Tokenizer.from_pretrained(model_name)
            model = GPT2LMHeadModel.from_pretrained(model_name, output_attentions=True)
        elif 'GroNLP/gpt2' in model_name:
            print(f"Loading model {model_name}...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = GPT2LMHeadModel.from_pretrained(model_name, output_attentions=True)

        if '_too_' in exp_file:
            critical_prefix = tokenizer.encode(' ook', add_special_tokens=False)
            # critical_prefix2 = tokenizer.encode(' ook een')
            # ook een: only 2 quartets in too_exp1
        else:
            critical_prefix = tokenizer.encode(' opnieuw een', add_special_tokens=False)

        type_observed_surprisals = defaultdict(dict)
        hidden_representation_criticalNEXT = defaultdict(dict)

        count_qs = 0

        for q in quartets:
            print(f"Quartet/Octet {q}")
            count_qs += 1
            for stim_type in quartets[q]:
                # prepare the model input
                prompt = quartets[q][stim_type]
                # print(f"  {stim_type}: {quartets[q][stim_type]}")

                # what comes after opnieuw een or ook is the focus word
                # focus_word = prompt.split('opnieuw een')[1].split()[0] if 'opnieuw een' in prompt else prompt.split(' ook')[1].split()[0]
                # print(f"  Focus word: '{focus_word}'")
                # fw = tokenizer.encode(focus_word, add_special_tokens=False)
                # print(f"  Focus word token ids: {fw}")
                # if len(fw) > 1:
                #     print(f"  WARNING: Focus word '{focus_word}' is tokenized into multiple tokens {fw}. This may affect the analysis.")

                inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

                model.eval()
                with torch.no_grad():
                    output = model(**inputs, output_hidden_states=True, output_attentions=True, return_dict=True)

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

                    # update critical pos to TOKEN NEXT TO CRITICAL WORD
                    # this is different from the original code
                    critical_pos = critical_pos_spill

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
                    #

                    hidden_rep_critical = output.hidden_states[selected_layer][0, critical_pos]
                    hidden_representation_criticalNEXT[stim_type][q] = hidden_rep_critical.numpy().tolist()

            # break  # only do the first quartet for testing
            # if count_qs == 2:
            #     break # only do the first 2 quartets for testing

        # compare the observed surprisals for the critical word across conditions
        for stim_type in type_observed_surprisals:
            sups = [type_observed_surprisals[stim_type][q] for q in type_observed_surprisals[stim_type]]
            print(f"{stim_type}: mean observed critical word surprisal: {np.mean(sups):.4f}, std: {np.std(sups):.4f}")

        # ttest between conditions
        stim_types = list(type_observed_surprisals.keys())
        for i in range(len(stim_types)):
            for j in range(i + 1, len(stim_types)):
                type1 = stim_types[i]
                type2 = stim_types[j]
                probs1 = []
                probs2 = []
                for qid in type_observed_surprisals[type1]:
                    if qid in type_observed_surprisals[type2]:
                        probs1.append(type_observed_surprisals[type1][qid])
                        probs2.append(type_observed_surprisals[type2][qid])
                t_stat, p_value = ttest_ind(probs1, probs2)
                print(f"T-test IND between {type1} and {type2}: t-statistic = {t_stat:.4f}, p-value = {p_value:.4f}")
                t_stat, p_value = ttest_rel(probs1, probs2)
                print(f"T-test REL between {type1} and {type2}: t-statistic = {t_stat:.4f}, p-value = {p_value:.4f}")

        # save the hidden representation values for the critical position as json
        with open(f'{model_text}_hiddenrep_criticalnext/hidden_representation_criticalNEXT_{model_text}_{exp_name}.json', 'w') as jsonfile:
            json.dump(hidden_representation_criticalNEXT, jsonfile)


