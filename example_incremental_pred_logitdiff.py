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
from matplotlib import font_manager
import matplotlib.image as mpimg
import matplotlib
from matplotlib.colors import LinearSegmentedColormap

# plot the top logitlens token per layer per position as a matrix
def plot_logitlens(layer_diffs, inp_tokens, stim_type, selected_sample):
    # plot predicted tokens as a matrix
    # x-axis: position in the input text (tokenizer outputs, decode)
    # layers on the y-axis
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.left'] = False
    plt.rcParams['axes.spines.bottom'] = False

    # logits = np.array([layer_diffs[ld] for ld in layer_diffs])
    # norm = mcolors.Normalize(vmin=logits.min(), vmax=logits.max())
    # plt.rcParams["font.family"] = "DejaVu Sans"
    # skip first layer
    layer_diffs = {k: v for k, v in layer_diffs.items() if k != 0}
    selected_layers = range(1, len(layer_diffs) + 1)
    num_layers = len(layer_diffs)
    num_positions = len(layer_diffs[1])
    # change range numpositions, don't print all positions, it could be too much, only print the last sentence
    selected_positions = range(num_positions)
    fig, ax = plt.subplots(figsize=(10, 10))
    # plot the differences as a heatmap matrix
    # cmap = plt.get_cmap("YlOrRd")
    # diverging
    # cmap = plt.get_cmap("RdYlGn")
    # # reverse so that red is higher, green is lower
    # cmap = cmap.reversed()
    #cmap = plt.get_cmap("coolwarm")
    # cmap = plt.get_cmap("PiYG")
    # cmap = cmap.reversed()
    cmap = plt.get_cmap("viridis")
    cmap = cmap.reversed()
    #
    # # Deep green to deep red (less garish than RdYlGn)
    # cmap = LinearSegmentedColormap.from_list(
    #     "custom", ["#1a5c3a", "#f8f8f2", "#8a1a2a"])

    #layer_diffs_np = np.array([layer_diffs[layer] for layer in selected_layers])
    #norm = mcolors.Normalize(vmin=layer_diffs_np.min(), vmax=layer_diffs_np.max())

    # normalize layer diffs

    # compute global vmin/vmax across everything you're plotting
    all_vals = np.array([layer_diffs[l][p] for l in selected_layers for p in selected_positions])
    norm = mcolors.Normalize(vmin=all_vals.min(), vmax=all_vals.max())

    for layer in selected_layers:
        for pos in selected_positions:
            # take norm per position across layers
            #norm = mcolors.Normalize(vmin=logits[:, pos].min(), vmax=logits[:, pos].max())
            # no norm
            bg = cmap((layer_diffs[layer][pos]))
            rect = mpatches.FancyBboxPatch(
                (pos + 0.04, layer + 0.04),
                0.92, 0.92,
                boxstyle="round,pad=0.02",
                facecolor=bg,
                linewidth=0.0,
                alpha=1,
                clip_on=False
            )
            ax.add_patch(rect)

    # xtick middle of rect
    ax.set_xticks(np.arange(len(selected_positions)) + 0.8)
    # turn off xtick labels for now, it can be too much, only print the last sentence tokens
    ax.set_xticklabels([])
    # ax.set_xticklabels([inp_tokens[i] for i in selected_positions], rotation=45, ha='right')
    # ytick middle of rect
    # layer numbers start at 1, so add 1 to the layer index
    ax.set_yticks(np.arange(num_layers) + 1.5)
    ax.set_yticklabels([f'{i+1}' for i in range(num_layers)], fontsize=20)
    ax.tick_params(length=0)
    plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='vertical', label='Logit Difference (word1 - word2)')
    #plt.title(stim_type, y=-0.08)
    # move title to bottom
    plt.tight_layout()
    #
    plt.savefig(f'logitlens_DIFFSLOG_{stim_type}_{selected_sample}.pdf', dpi=300)
    # plt.show()
    plt.close()


model_name = 'yhavinga/gpt2-medium-dutch'
print(f"Loading model {model_name}...")
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name, output_attentions=True)
model.eval()

exp_file = 'exp_data/stimuli_exp1_final.csv'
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

        quartets[id][stim_type] = text

selected_sample = '1' # change this to select a different sample from the experiment
print(f"Reading experiment file {exp_file} and processing sample {selected_sample}...")

critical_prefix = tokenizer.encode(' opnieuw een', add_special_tokens=False)

word1 = ' appel'
word2 = ' peer'
word1_tokenized = tokenizer.encode(word1, add_special_tokens=False)
word2_tokenized = tokenizer.encode(word2, add_special_tokens=False)
print(f"Tokenized '{word1}': {word1_tokenized}")
print(f"Tokenized '{word2}': {word2_tokenized}")

test_sentence = 'Ik heb een appel en een peer'
test_sentence_tokenized = tokenizer.encode(test_sentence, add_special_tokens=False)
print(f"Tokenized test sentence '{test_sentence}': {test_sentence_tokenized}")

for stim_type in quartets[selected_sample]:
    print(f"Processing stimulus type: {stim_type}")
    prompt = quartets[selected_sample][stim_type]
    print(prompt)
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

    with torch.no_grad():
        output = model(**inputs, output_hidden_states=True, output_attentions=True, return_dict=True)

        layer_diffs = defaultdict(list)

        # for every token and every layer, check if word1 or word2 is more likely in the next token prediction
        # use logitlens
        for layer_idx in range(len(output.hidden_states)):
            hidden_states = output.hidden_states[layer_idx]
            # apply layernorm
            # (it seems that output.logits is already after ln_f)
            # output.logits is equal to model.lm_head(output.hidden_states[-1])
            # so don't apply it for the last layer hidden states
            if layer_idx == len(output.hidden_states) - 1:
                layer_logits = model.lm_head(hidden_states)
            else:
                layer_logits = model.lm_head(model.transformer.ln_f(hidden_states))

            # # get the probabilities for word1 and word2
            # probs = torch.softmax(layer_logits, dim=-1)[0]
            # keep probs as logits and plot the difference instead
            probs = layer_logits[0]
            flag = False
            for token_idx in range(len(inputs.input_ids[0])):
                current_word = tokenizer.decode(inputs.input_ids[0][token_idx])
                if current_word  != ' opnieuw':
                    if not flag:
                        continue
                else:
                    flag = True

                print(current_word)

                prob_word1 = probs[token_idx][word1_tokenized[0]].item()
                prob_word2 = probs[token_idx][word2_tokenized[0]].item()

                diff = prob_word1 - prob_word2
                layer_diffs[layer_idx].append(diff)

        input_tks = [tokenizer.decode([t]) for t in inputs.input_ids[0]]
        plot_logitlens(layer_diffs, input_tks, stim_type, selected_sample)

