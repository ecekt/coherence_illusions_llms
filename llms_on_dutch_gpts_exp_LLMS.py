import os
import torch
from transformers import AutoTokenizer, AutoModel, GPT2Tokenizer, GPTNeoForCausalLM, GPT2LMHeadModel, AutoModelForCausalLM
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
import argparse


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


def logit_to_colors(lg, logits):
    cmap = plt.get_cmap("viridis")
    norm = mcolors.Normalize(vmin=logits.min(), vmax=logits.max())
    bg = cmap(norm(lg))
    # pick white or black text based on luminance of bg
    r, g, b, _ = bg
    lum = 0.299*r + 0.587*g + 0.114*b
    fg = "#ffffff" if lum < 0.5 else "#0d0f18"
    return bg, fg

def logit_lens(hidden_states, top_k, tokenizer, norm_flag, model):
    lmhead = model.lm_head
    logitlens = []
    logitlens_tokens = []
    for i, hidden_state in enumerate(hidden_states):
        layer_tokens = []
        if norm_flag:
            hidden_state = model.transformer.ln_f(hidden_state)
        logits = lmhead(hidden_state)
        topk_logits, topk_indices = torch.topk(logits, top_k, dim=-1)
        logitlens.append(topk_logits)
        for tk in range(topk_indices.shape[1]):
            topk_tokens = [tokenizer.decode(t) for t in topk_indices[0][tk]]
            layer_tokens.append(topk_tokens)

        logitlens_tokens.append(layer_tokens)

    return logitlens, logitlens_tokens


# plot the top logitlens token per layer per position as a matrix
def plot_logitlens(logitlens_logits, logitlens_tokens, inputs, model_name):
    # plot predicted tokens as a matrix
    # x-axis: position in the input text (tokenizer outputs, decode)
    # layers on the y-axis
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.left'] = False
    plt.rcParams['axes.spines.bottom'] = False

    # plt.rcParams["font.family"] = "DejaVu Sans"

    num_layers = len(logitlens_logits)
    num_positions = logitlens_logits[0].shape[1]
    fig, ax = plt.subplots(figsize=(15, 12))
    for layer in range(num_layers):
        for pos in range(num_positions):
            text = logitlens_tokens[layer][pos][0].strip() # top token
            logit = logitlens_logits[layer][0][pos][0].item() # logit value of the top token
            # color normalized per position
            bg, fg = logit_to_colors(logit, torch.stack(logitlens_logits)[:, 0, pos, 0])
            #rect = plt.Rectangle([pos, layer], 1, 1, facecolor='white', edgecolor="gray", linewidth=0.8, clip_on=False)
            rect = mpatches.FancyBboxPatch(
                (pos + 0.04, layer + 0.04),
                0.92, 0.92,
                boxstyle="round,pad=0.02",
                facecolor=bg,
                edgecolor=(*bg[:3], 0.4),
                linewidth=0.6,
                clip_on=False
            )
            ax.add_patch(rect)
            ax.text(pos + 0.5, layer + 0.5, text,
                    ha="center", va="center", fontsize=11, fontweight="bold", color=fg)
        # xtick middle of rect
        ax.set_xticks(np.arange(num_positions) + 0.5)
        ax.set_xticklabels([tokenizer.decode([t]).strip() for t in inputs.input_ids[0]]) #, rotation=90)
        # ytick middle of rect
        ax.set_yticks(np.arange(num_layers) + 0.5)
        ax.set_yticklabels([f'{i}' for i in range(num_layers)])
        # ax.set_title(f'Top logitlens token per layer for {model_name}')
        ax.tick_params(length=0)
    plt.tight_layout()
    model_text = '_'.join(model_name.split('/'))
    plt.savefig(f'logitlens_{model_text}.png', dpi=300)
    plt.show()
    plt.close()


def plot_critical_logits_tokens(critical_logits, critical_tokens, model_name, quartet_id, stim_type, experiment, layer_id):
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.top'] = False

    critical_logits_layer = critical_logits[layer_id]
    critical_tokens_layer = critical_tokens[layer_id]

    # horizontal bar plot where y axis shows tokens, x axis shows logit values
    fig, ax = plt.subplots(figsize=(8, 4))
    y_pos = np.arange(len(critical_tokens_layer))
    ax.barh(y_pos, critical_logits_layer.cpu().numpy(), align='center', color='skyblue')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(critical_tokens_layer)
    ax.invert_yaxis()  # labels read top-to-bottom
    ax.set_xlabel('Logit Value')
    ax.set_title(f'Critical point top tokens at layer {layer_id} for {model_name}\n{quartet_id} - {stim_type}')
    plt.tight_layout()
    model_text = '_'.join(model_name.split('/'))
    plt.savefig(f'{model_text}/critical_logits_{model_text}_{experiment}_stimset{quartet_id}_{stim_type}_layer{layer_id}.png', dpi=300)
    #plt.show()
    plt.close()


# main to get args
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-model_name', type=str, default='eurollm') # options: eurollm, qwen, llama, aya, geitje

    args = parser.parse_args()

    model_name_arg = args.model_name

    ###
    # text = 'Ik heb een hond die graag speelt.'

    apply_norm = False

    selected_layer = -1 # right now only for plotting the final critical point logits
    # and for extracting the hidden representation at the critical point

    exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv',
                    'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',
                    'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                    'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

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

        # model_names = ['utter-project/EuroLLM-9B-2512',
        #                "Qwen/Qwen3-8B",
        #                "meta-llama/Llama-3.1-8B",
        #                "CohereLabs/aya-expanse-8b"
        #                ]

        model_names_dict = {
            'eurollm': 'utter-project/EuroLLM-9B-2512',
            'qwen': "Qwen/Qwen3-8B",
            'llama': "meta-llama/Llama-3.1-8B",
            'aya': "CohereLabs/aya-expanse-8b",
            'geitje': "BramVanroy/GEITje-7B-ultra"}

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

        model_names = [model_names_dict[model_name_arg]] # adapted to have single model_name actually - args

        for model_name in model_names:
            model_text = '_'.join(model_name.split('/'))
            print(f"Processing model: {model_name}")
            if not os.path.exists(model_text):
                os.makedirs(model_text)
            # else:
            #     # remove contents to generate new plots
            #     for fl in os.listdir(model_text):
            #         os.remove(os.path.join(model_text, fl))

            if 'utter-project/EuroLLM' in model_name:
                print(f"Loading model {model_name}...")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto", attn_implementation="eager")
            elif 'Qwen/Qwen3' in model_name:
                print(f"Loading model {model_name}...")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto", attn_implementation="eager")
            elif 'meta-llama/Llama-3.1' in model_name:
                print(f"Loading model {model_name}...")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto", attn_implementation="eager")
            elif 'CohereLabs/aya-expanse' in model_name:
                print(f"Loading model {model_name}...")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto", attn_implementation="eager")
            elif "BramVanroy/GEITje-7B-ultra" in model_name:
                print(f"Loading model {model_name}...")
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto", attn_implementation="eager")

            if '_too_' in exp_file:
                critical_prefix = tokenizer.encode(' ook', add_special_tokens=False)
                # critical_prefix2 = tokenizer.encode(' ook een')
                # ook een: only 2 quartets in too_exp1
                if model_name == 'BramVanroy/GEITje-7B-ultra':
                    critical_prefix = tokenizer.encode('ook', add_special_tokens=False)
            else:
                critical_prefix = tokenizer.encode(' opnieuw een', add_special_tokens=False)
                if model_name == 'BramVanroy/GEITje-7B-ultra':
                    critical_prefix = tokenizer.encode('opnieuw een', add_special_tokens=False)

            type_observed_surprisals = defaultdict(dict)
            attention_entropy_critical = defaultdict(dict)
            hidden_representation_critical = defaultdict(dict)
            energy_critical = defaultdict(dict)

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

                    # for eurollm and llama
                    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

                    if model_name == 'Qwen/Qwen3-8B':
                        messages = [
                            {"role": "user", "content": prompt}
                        ]
                        text = tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False  # Switches between thinking and non-thinking modes. Default is True.
                        )
                        inputs = tokenizer([text], return_tensors="pt").to(model.device)
                    elif model_name == 'CohereLabs/aya-expanse':
                        messages = [{"role": "user", "content": prompt}]
                        inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                               return_tensors="pt").to(model.device)
                    elif model_name == 'BramVanroy/GEITje-7B-ultra':
                        messages = [
                            {"role": "user", "content": prompt},
                        ]
                        inputs = tokenizer.apply_chat_template(
                            messages,
                            add_generation_prompt=True,
                            tokenize=True,
                            return_dict=True,
                            return_tensors="pt",
                        ).to(model.device)


                    model.eval()
                    with torch.no_grad():
                        output = model(**inputs, output_hidden_states=True, output_attentions=True, return_dict=True)

                        # logitlens_logits, logitlens_tokens = logit_lens(output.hidden_states, top_k=5, tokenizer=tokenizer, norm_flag=apply_norm, model=model)

                        # find the position of the critical word in the input ids
                        # this is the position where we will PREDICT the critical word
                        # so we want to see what happens after 'een'
                        critical_pos = None
                        for i in range(len(inputs.input_ids[0]) - len(critical_prefix) + 1):
                            if (inputs.input_ids[0][i:i + len(critical_prefix)] == torch.tensor(critical_prefix).to(model.device)).all():
                                critical_pos = i + len(critical_prefix) - 1
                                # word after critical
                                critical_pos_spill = i + len(critical_prefix)
                                break

                        #logitlens_logits_critical = [layer_logits[0][critical_pos] for layer_logits in logitlens_logits]
                        #logitlens_tokens_critical = [layer_tokens[critical_pos] for layer_tokens in logitlens_tokens]

                        # print(logitlens_tokens_critical)

                        # convert data type of logits from bfloat16 to float32 for plotting
                        #logitlens_logits_critical = [lgts.cpu().float() for lgts in logitlens_logits_critical]

                        # plot_critical_logits_tokens(logitlens_logits_critical, logitlens_tokens_critical, model_name, q, stim_type,
                        #                             exp_name, selected_layer)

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
                        hidden_representation_critical[stim_type][q] = hidden_rep_critical.cpu().float().numpy().tolist()

                        # calculate energies for this model only right now
                        if model_name == 'yhavinga/gpt2-medium-dutch' or model_name == 'yhavinga/gpt2-large-dutch':
                            all_layer_energies = []
                            for lyy in range(len(output.attentions)):
                                Q, K, V = get_qkv_activations(model, inputs, layer_idx=lyy)
                                # Q is always the critical position, K and V are all previous positions
                                critical_q = Q[0, critical_pos]  # Shape: (hidden_size,)
                                previous_ks = K[0, :critical_pos]  # Shape: (critical_pos, hidden_size)
                                previous_vs = V[0, :critical_pos]  # Shape: (critical_pos, hidden_size)

                                # calculate initial energy
                                beta = 1 / math.sqrt(critical_q.shape[0])  # common scaling for attention
                                energy = energy_nonnegative(critical_q, previous_ks, beta).item()
                                # print(f"Initial energy: {energy:.4f}")
                                all_layer_energies.append(energy)
                            energy_critical[stim_type][q] = all_layer_energies


                        # only for eurollm
                        if model_name == 'utter-project/EuroLLM-9B-2512':
                            # calculate attention entropy for the critical position across layers and heads
                            attentions = output.attentions
                            all_layer_entropies = []
                            for la in range(len(attentions)):
                                layer_attention = attentions[la]  # Shape: (batch_size, num_heads, seq_len, seq_len)
                                all_head_entropies = []
                                for head_idx in range(layer_attention.shape[1]):
                                    head_attention = layer_attention[0, head_idx]  # Shape: (seq_len, seq_len)
                                    # attention weights from the critical position
                                    critical_attention_weights = head_attention[critical_pos]
                                    # these are already probs and they sum up to 1
                                    # only the ones before the critical position, as the rest is 0
                                    # critical_attention_weights = critical_attention_weights[:critical_pos]
                                    # these don't sum up to 1, because we remove the attention to self

                                    # entropy(critical_attention_weights, base=2)
                                    # # equals
                                    # entropy(critical_attention_weights[:critical_pos + 1], base=2)

                                    # stop at one word before critical
                                    critical_attention_weights = critical_attention_weights[:critical_pos]
                                    # normalize
                                    critical_attention_weights = critical_attention_weights / (critical_attention_weights.sum() + 1e-10)

                                    entropy_score = entropy(critical_attention_weights.cpu(), base=2)
                                    all_head_entropies.append(entropy_score)

                                all_layer_entropies.append(all_head_entropies)

                            attention_entropy_critical[stim_type][q] = all_layer_entropies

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

            # save the observed surprisal values for the critical word in a csv file for later analysis
            with open(f'{model_text}/observed_surprisals_{model_text}_{exp_name}.csv', 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['Stimulus Type', 'Set ID', 'Observed Surprisal'])
                for stim_type in type_observed_surprisals:
                    for quartet_id in type_observed_surprisals[stim_type]:
                        surprisal_value = type_observed_surprisals[stim_type][quartet_id]
                        writer.writerow([stim_type, quartet_id, surprisal_value])

            if model_name == 'utter-project/EuroLLM-9B-2512':
                # save the attention entropy values for the critical position across layers in a csv file for later analysis
                with open(f'{model_text}/attention_entropy_critical_{model_text}_{exp_name}.csv', 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(['Stimulus Type', 'Set ID', 'Layer', 'Head', 'Attention Entropy'])
                    for stim_type in attention_entropy_critical:
                        for quartet_id in attention_entropy_critical[stim_type]:
                            stim_quartet_layer_entropies = attention_entropy_critical[stim_type][quartet_id]
                            for layer_id, layer_entropies in enumerate(stim_quartet_layer_entropies):
                                for head_id, entropy_value in enumerate(layer_entropies):
                                    writer.writerow([stim_type, quartet_id, layer_id, head_id, entropy_value])


            # save the hidden representation values for the critical position as json
            with open(f'{model_text}/hidden_representation_critical_{model_text}_{exp_name}.json', 'w') as jsonfile:
                json.dump(hidden_representation_critical, jsonfile)
            #
            # # save the energy values for the critical position across layers as json
            # with open(f'{model_text}/energy_critical_{model_text}_{exp_name}.json', 'w') as jsonfile:
            #     json.dump(energy_critical, jsonfile)
