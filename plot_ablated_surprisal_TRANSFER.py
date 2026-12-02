import json
import matplotlib.pyplot as plt
import numpy as np
import csv
import os
import pandas as pd
from collections import defaultdict
from scipy.stats import ttest_rel


vis_path = "plots_ablated_surprisal"
if not os.path.exists(vis_path):
    os.makedirs(vis_path)

# turn off top and right spines of the plot
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

exp_file_dict = {#'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'}
                'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv'}
                # 'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                # 'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

model_names = [#'yhavinga/gpt-neo-125M-dutch',
                   'yhavinga/gpt2-medium-dutch',
                #   'yhavinga/gpt2-large-dutch',
                 #  'yhavinga/gpt-neo-1.3B-dutch',
                  # 'GroNLP/gpt2-small-dutch'
                   ]

# # debug
# exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'}

for exp_name in exp_file_dict:

    print(f"Processing experiment: {exp_name}")
    surprisal_data = defaultdict(list)
    surprisal_data_ablated = defaultdict(list)

    for model_name in model_names:
        print(f"Processing model: {model_name}")
        model_text = model_name.replace("/", "_")

        file_surprisals_orig = f"observed_surprisals_{model_text}_{exp_name}_ORIGINAL.csv"
        file_surprisals_ablated = f"observed_surprisals_{model_text}_{exp_name}_ABLATED_transferfromexp1opnieuw.csv"

        # df surprisals
        df_surprisals = pd.read_csv(file_surprisals_orig)
        unique_stim_types = df_surprisals['Stimulus Type'].unique()
        if 'opnieuw' in exp_name:
            unique_stim_types = sorted(unique_stim_types) # for better visualization, the other one is fine
        for stim_type in unique_stim_types:
            mean_surprisal = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Observed Surprisal'].mean()
            std_surprisal = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Observed Surprisal'].std()
            # prepare for barplot
            surprisal_data[model_name].append({'stim_type': stim_type, 'mean_surprisal': mean_surprisal, 'std_surprisal': std_surprisal})

        # df surprisals ablated
        df_surprisals_ablated = pd.read_csv(file_surprisals_ablated)
        unique_stim_types_ablated = df_surprisals_ablated['Stimulus Type'].unique()
        if 'opnieuw' in exp_name:
            unique_stim_types_ablated = sorted(unique_stim_types_ablated) # for better visualization, the other one is fine
        for stim_type in unique_stim_types_ablated:
            mean_surprisal_ablated = df_surprisals_ablated[df_surprisals_ablated['Stimulus Type'] == stim_type]['Observed Surprisal'].mean()
            std_surprisal_ablated = df_surprisals_ablated[df_surprisals_ablated['Stimulus Type'] == stim_type]['Observed Surprisal'].std()
            # prepare for barplot
            surprisal_data_ablated[model_name].append({'stim_type': stim_type, 'mean_surprisal': mean_surprisal_ablated, 'std_surprisal': std_surprisal_ablated})

        # bar chart, original vs ablated, stim_types next to each other
        x = np.arange(len(unique_stim_types))  # the label locations
        width = 0.35  # the width of the bars
        fig, ax = plt.subplots(figsize=[6, 3])
        for i, model_name in enumerate(model_names):
            means_orig = [entry['mean_surprisal'] for entry in surprisal_data[model_name]]
            stds_orig = [entry['std_surprisal'] for entry in surprisal_data[model_name]]
            means_ablated = [entry['mean_surprisal'] for entry in surprisal_data_ablated[model_name]]
            stds_ablated = [entry['std_surprisal'] for entry in surprisal_data_ablated[model_name]]
            ax.bar(x - width/2 + i*width, means_orig, width,  label=f'Original', capsize=5)
            ax.bar(x + width/2 + i*width, means_ablated, width,label=f'Ablated', capsize=5)
        ax.set_xlabel('Stimulus Type')
        ax.set_ylabel('Mean Observed Surprisal')
        #ax.set_title(f'Mean Observed Surprisal by Stimulus Type and Model ({exp_name})')
        ax.set_xticks(x)
        ax.set_xticklabels(unique_stim_types)
        ax.legend()

        plt.grid(axis="y", color="#e0e0e0", linewidth=0.8, zorder=0)
        plt.gca().set_axisbelow(True)  # bars draw on top of grid lines

        plt.tight_layout()
        plt.savefig(f"{vis_path}/surprisal_orig_ablated_TRANSFERexp1_comparison_{model_text}_{exp_name}.png", dpi=300, bbox_inches='tight')
        plt.close()