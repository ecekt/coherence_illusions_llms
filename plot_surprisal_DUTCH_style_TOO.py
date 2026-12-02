import json
import matplotlib.pyplot as plt
import numpy as np
import csv
import os
import pandas as pd
from collections import defaultdict
from scipy.stats import ttest_rel
from cycler import cycler

COLORS = ["#4a7fcb", "#e07c54", "#5aab7e", "#c45c6a", "#9b72cf", "#c8963e"]
plt.rcParams["axes.prop_cycle"] = cycler(color=COLORS)
plt.rcParams.update({
    'font.size':        13,
    'axes.titlesize':   14,
    'axes.labelsize':   13,
    'xtick.labelsize':  12,
    'ytick.labelsize':  12,
    'legend.fontsize':  11,
})

vis_path = "plots_surprisal_DUTCHmodels_style_TOO"
if not os.path.exists(vis_path):
    os.makedirs(vis_path)

# turn off top and right spines of the plot
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

exp_file_dict = {
                'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                }

stim_type_map = {'M_M': 'MAMA',
                 'MM_M': 'MIMA',
                 'M_MM': 'MAMI',
                 'MM_MM': 'MIMI'}

model_names = [    'GroNLP/gpt2-small-dutch',
                    'yhavinga/gpt-neo-125M-dutch',
                   'yhavinga/gpt2-medium-dutch',
                   'yhavinga/gpt2-large-dutch',
                   'yhavinga/gpt-neo-1.3B-dutch',
                    "BramVanroy/GEITje-7B-ultra"
                   ]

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
            count_samples = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Observed Surprisal'].count()
            stderr_surprisal = std_surprisal / np.sqrt(count_samples) if count_samples > 0 else 0
            # prepare for barplot
            surprisal_data[model_name].append({'stim_type': stim_type, 'mean_surprisal': mean_surprisal, 'std_surprisal': std_surprisal, 'stderr_surprisal': stderr_surprisal})

    # plot surprisal barplot
    #plt.figure(figsize=(15, 6))
    plt.figure(figsize=(8, 4))
    for model_name in model_names:
        model_data = surprisal_data[model_name]
        stim_types = [d['stim_type'] for d in model_data]
        mean_surprisals = [d['mean_surprisal'] for d in model_data]
        std_surprisals = [d['std_surprisal'] for d in model_data]
        stderr_surprisals = [d['stderr_surprisal'] for d in model_data]
        # bars should be next to each other, so we need to shift the x values for each model
        # make sure x values are in the middle of the bars and there are spaces between the bar groups
        x = np.arange(len(stim_types)) + (model_names.index(model_name) - len(model_names) / 2) * 0.15 + 0.075
        plt.bar(x, mean_surprisals, width=0.15, label=model_name.split("/")[1])
        # # plt.errorbar(x, mean_surprisals, yerr=std_surprisals, fmt='none', ecolor='black', capsize=2.5, capthick=1.0,
        #              alpha=0.5, elinewidth=1.2)
        plt.errorbar(x, mean_surprisals, yerr=stderr_surprisals, fmt='none', ecolor='black', capsize=2.5, capthick=1.0,
                     alpha=0.5, elinewidth=1.2)

    if exp_name == 'exp2_opnieuw':
        plt.axvline(3.5, color='#bbbbbb', linewidth=1.0, linestyle=(0, (4, 4)), zorder=0)

    # plt.xlabel('Stimulus Type')
    unique_stim_types = [stim_type_map[sty] for sty in unique_stim_types]
    plt.xticks(np.arange(len(unique_stim_types)), unique_stim_types)
    plt.ylabel('Mean Observed Surprisal')
    # plt.title(f'Mean Observed Surprisal by Stimulus Type for {exp_name}')
    plt.grid(axis="y", color="#e0e0e0", linewidth=0.8, zorder=0)
    plt.gca().set_axisbelow(True)  # bars draw on top of grid lines
    plt.legend()
    plt.savefig(f"{vis_path}/surprisal_{exp_name}.pdf", dpi=300, bbox_inches='tight')
    plt.close()


