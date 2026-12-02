import json
import matplotlib.pyplot as plt
import numpy as np
import csv
import os
import pandas as pd
from collections import defaultdict
from scipy.stats import ttest_rel


vis_path = "plots_surprisal_attention_entropy_EUROLLM"
if not os.path.exists(vis_path):
    os.makedirs(vis_path)

# turn off top and right spines of the plot
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv',
                'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',
                'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

model_names = ['utter-project/EuroLLM-9B-2512'
             ]

# # debug
# exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'}
single_model_index = 0 # entropy only from eurollm

for exp_name in exp_file_dict:

    print(f"Processing experiment: {exp_name}")
    surprisal_data = defaultdict(list)
    attention_data = defaultdict(list)

    for model_name in model_names:
        print(f"Processing model: {model_name}")
        model_text = model_name.replace("/", "_")

        file_surprisals = f"{model_text}/observed_surprisals_{model_text}_{exp_name}.csv"
        file_attention_entropy = f"{model_text}/attention_entropy_critical_{model_text}_{exp_name}.csv"

        # df surprisals
        df_surprisals = pd.read_csv(file_surprisals)
        unique_stim_types = df_surprisals['Stimulus Type'].unique()
        if 'opnieuw' in exp_name:
            unique_stim_types = sorted(unique_stim_types) # for better visualization, the other one is fine
        for stim_type in unique_stim_types:
            mean_surprisal = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Observed Surprisal'].mean()
            std_surprisal = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Observed Surprisal'].std()
            # prepare for barplot
            surprisal_data[model_name].append({'stim_type': stim_type, 'mean_surprisal': mean_surprisal, 'std_surprisal': std_surprisal})

        # attention entropy
            df_attention_entropy = pd.read_csv(file_attention_entropy)
            for stim_type in unique_stim_types:
                # layers
                for layer in df_attention_entropy['Layer'].unique():
                    mean_attention_entropy = df_attention_entropy[
                        (df_attention_entropy['Stimulus Type'] == stim_type) & (
                                    df_attention_entropy['Layer'] == layer)]['Attention Entropy'].mean()
                    std_attention_entropy = df_attention_entropy[
                        (df_attention_entropy['Stimulus Type'] == stim_type) & (
                                    df_attention_entropy['Layer'] == layer)]['Attention Entropy'].std()
                    attention_data[model_name].append({'stim_type': stim_type, 'layer': layer, 'mean_attention_entropy': mean_attention_entropy, 'std_attention_entropy': std_attention_entropy})

        # attention entropy, but separate heads
        heads_data = defaultdict(list)
        for stim_type in unique_stim_types:
            for layer in df_attention_entropy['Layer'].unique():
                for head in df_attention_entropy['Head'].unique():
                    mean_attention_entropy = df_attention_entropy[(df_attention_entropy['Stimulus Type'] == stim_type) & (df_attention_entropy['Layer'] == layer) & (df_attention_entropy['Head'] == head)]['Attention Entropy'].mean()
                    std_attention_entropy = df_attention_entropy[(df_attention_entropy['Stimulus Type'] == stim_type) & (df_attention_entropy['Layer'] == layer) & (df_attention_entropy['Head'] == head)]['Attention Entropy'].std()
                    heads_data[model_name].append({'stim_type': stim_type, 'layer': layer, 'head': head, 'mean_attention_entropy': mean_attention_entropy, 'std_attention_entropy': std_attention_entropy})

        if model_name == model_names[single_model_index]:

            # plot attention entropy only for one model to focus on the differences between stimulus types
            plt.figure(figsize=(15, 6))
            model_name = model_names[single_model_index]
            model_data = attention_data[model_name]
            for stim_type in unique_stim_types:
                mean_attention_entropies = [d['mean_attention_entropy'] for d in model_data if
                                            d['stim_type'] == stim_type]
                std_attention_entropies = [d['std_attention_entropy'] for d in model_data if
                                           d['stim_type'] == stim_type]
                layers = [d['layer'] for d in model_data if d['stim_type'] == stim_type]
                plt.errorbar(layers, mean_attention_entropies, yerr=std_attention_entropies, label=f"{stim_type}")
            plt.xlabel('Layer')
            plt.ylabel('Mean Attention Entropy')
            plt.title(f'Mean Attention Entropy by Layer for {model_name} - {exp_name}')
            # make text of legend smaller
            plt.legend(fontsize='small')
            plt.savefig(f"{vis_path}/attention_entropy_{model_name.replace('/', '_')}_{exp_name}.pdf", dpi=300,
                        bbox_inches='tight')
            plt.close()

            # plot difference heatmap for attention entropy between stimulus types, for each layer and head
            # for a single model
            model_name = model_names[single_model_index]
            model_data = heads_data[model_name]
            layers = sorted(set(d['layer'] for d in model_data))
            heads = sorted(set(d['head'] for d in model_data))
            no_layers = len(layers)
            no_heads = len(heads)
            # matrix
            # difference between mean attention entropy of each stimulus type, for each layer and head

            # for pairs of unique stim types
            for st1 in range(len(unique_stim_types)):
                for st2 in range(st1 + 1, len(unique_stim_types)):
                    stim_type_1 = unique_stim_types[st1]
                    stim_type_2 = unique_stim_types[st2]

                    diff_matrix = np.zeros((no_layers, no_heads))
                    for i, layer in enumerate(layers):
                        for j, head in enumerate(heads):
                            mean_attention_entropies = {}
                            for stim_type in unique_stim_types:
                                mean_attention_entropies[stim_type] = \
                                [d['mean_attention_entropy'] for d in model_data if
                                 d['stim_type'] == stim_type and d['layer'] == layer and d['head'] == head][0]
                            # difference between first two stimulus types
                            diff_matrix[i, j] = mean_attention_entropies[stim_type_1] - mean_attention_entropies[
                                stim_type_2]

                    # plot heatmap of the difference matrix
                    plt.figure(figsize=(8, 6))
                    plt.imshow(diff_matrix, cmap='coolwarm', vmin=-np.max(np.abs(diff_matrix)),
                               vmax=np.max(np.abs(diff_matrix)))
                    plt.colorbar(label=f'Mean attention entropy difference ({stim_type_1} - {stim_type_2})')
                    plt.xticks(np.arange(0, no_heads, 5), heads[::5])
                    plt.yticks(np.arange(0, no_layers, 5), layers[::5])
                    # order y axis from top to bottom
                    plt.gca().invert_yaxis()
                    plt.xlabel('Head')
                    plt.ylabel('Layer')
                    #plt.title(
                    #    f'Attention entropy difference between {stim_type_1} and {stim_type_2} for {model_name} - {exp_name}')
                    plt.savefig(
                        f"{vis_path}/attention_entropy_diff_heatmap_invertedy_{model_name.replace('/', '_')}_{exp_name}_{stim_type_1}_vs_{stim_type_2}.pdf",
                        dpi=300, bbox_inches='tight')
            plt.close()

    # plot surprisal barplot
    plt.figure(figsize=(15, 6))
    for model_name in model_names:
        model_data = surprisal_data[model_name]
        stim_types = [d['stim_type'] for d in model_data]
        mean_surprisals = [d['mean_surprisal'] for d in model_data]
        std_surprisals = [d['std_surprisal'] for d in model_data]
        # bars should be next to each other, so we need to shift the x values for each model
        # make sure x values are in the middle of the bars and there are spaces between the bar groups
        x = np.arange(len(stim_types)) + (model_names.index(model_name) - len(model_names) / 2) * 0.15 + 0.075
        plt.bar(x, mean_surprisals, yerr=std_surprisals, width=0.15, label=model_name)
    plt.xlabel('Stimulus Type')
    plt.xticks(np.arange(len(unique_stim_types)), unique_stim_types)
    plt.ylabel('Mean Observed Surprisal')
    plt.title(f'Mean Observed Surprisal by Stimulus Type for {exp_name}')
    plt.legend()
    plt.savefig(f"{vis_path}/surprisal_{exp_name}_EUROLLM.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # plot attention entropy
    # this one not a barplot, but a line plot with error bars for each layer
    plt.figure(figsize=(15, 6))
    for model_name in model_names:
        model_data = attention_data[model_name]
        for stim_type in unique_stim_types:
            mean_attention_entropies = [d['mean_attention_entropy'] for d in model_data if d['stim_type'] == stim_type]
            std_attention_entropies = [d['std_attention_entropy'] for d in model_data if d['stim_type'] == stim_type]
            layers = [d['layer'] for d in model_data if d['stim_type'] == stim_type]
            plt.errorbar(layers, mean_attention_entropies, yerr=std_attention_entropies, label=f"{model_name} - {stim_type}")
    plt.xlabel('Layer')
    plt.ylabel('Mean Attention Entropy')
    plt.title(f'Mean Attention Entropy by Layer for {exp_name}')
    # make text of legend smaller
    plt.legend(fontsize='small')
    plt.savefig(f"{vis_path}/attention_entropy_{exp_name}_EUROLLM.pdf", dpi=300, bbox_inches='tight')
    plt.close()



