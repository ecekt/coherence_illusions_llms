# plot energy of query against previous keys

import json
import matplotlib.pyplot as plt
import numpy as np
import csv
import os
import pandas as pd
from collections import defaultdict
from scipy.stats import ttest_rel, ttest_ind
import seaborn as sns

vis_path = "plots_energy2_MISMATCHBASELINE"
if not os.path.exists(vis_path):
    os.makedirs(vis_path)

# turn off top and right spines of the plot
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

plt.style.use('seaborn-v0_8-whitegrid')
#plt.style.use('seaborn-v0_8-muted')

# color palette matplotlib set1
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=plt.cm.Set1.colors)

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'} #,
                #'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',
                # 'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                # 'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

model_names = [#'yhavinga/gpt-neo-125M-dutch',
                   'yhavinga/gpt2-medium-dutch',
                   'yhavinga/gpt2-large-dutch'#,
                  # 'yhavinga/gpt-neo-1.3B-dutch',
                  # 'GroNLP/gpt2-small-dutch'
                   ]

for exp_name in exp_file_dict:

    print(f"Processing experiment: {exp_name}")

    for model_name in model_names:

        plt.figure(figsize=[5, 3])

        print(f"Processing model: {model_name}")
        model_text = model_name.replace("/", "_")

        with open(f"{model_text}_energy2/energy_critical_NEXT_{model_text}_{exp_name}.json", 'r') as f:
            energy_dict = json.load(f)

        # ttest between conditions per layer
        stim_types = list(energy_dict.keys())
        for i in range(len(stim_types)):
            for j in range(i + 1, len(stim_types)):
                type1 = stim_types[i]
                type2 = stim_types[j]
                # all stimuli have the same number of layers (depends on the model)
                no_layers = len(energy_dict[type1][next(iter(energy_dict[type1]))])
                for layer in range(no_layers):
                    energy_type1 = [energy_dict[type1][stimid][layer] for stimid in energy_dict[type1]]
                    energy_type2 = [energy_dict[type2][stimid][layer] for stimid in energy_dict[type2]]
                    t_stat, p_value = ttest_rel(energy_type1, energy_type2)
                    print(f"Layer {layer}: {type1} vs {type2} - t-statistic: {t_stat:.4f}, p-value: {p_value:.4f}")

        # # per layer normalization terms
        # norm_terms_min = []
        # norm_terms_max = []
        # for layer in range(no_layers):
        #     all_energies_layer = []
        #     for stim_type in energy_dict:
        #         for stimid in energy_dict[stim_type]:
        #             all_energies_layer.append(energy_dict[stim_type][stimid][layer])
        #     norm_terms_min.append(min(all_energies_layer))
        #     norm_terms_max.append(max(all_energies_layer))

        # use MA_MA and M_M as baseline conditions
        if 'MI_MI' in energy_dict:
            baseline_condition = 'MI_MI'
        elif 'M_M' in energy_dict:
            baseline_condition = 'M_M'

        baseline_mean = []
        for layer in range(no_layers):
            baseline_energy = [energy_dict[baseline_condition][stimid][layer] for stimid in energy_dict[baseline_condition]]
            baseline_mean.append(np.mean(baseline_energy))

        # plot line chart
        # mean energy per condition per layer for the given model
        for stim_type in energy_dict:
            mean_energy_per_layer = []
            for layer in range(len(energy_dict[stim_type][next(iter(energy_dict[stim_type]))])):
                mean_energy = np.mean([energy_dict[stim_type][stimid][layer] for stimid in energy_dict[stim_type]])
                mean_energy_normalized = mean_energy - baseline_mean[layer]
                mean_energy_per_layer.append(mean_energy_normalized)
            plt.plot(mean_energy_per_layer, label=f"{stim_type}")

        #plt.title(f"Mean Energy per Layer for {exp_name}")
        #plt.xlabel("Layer")
        plt.ylabel("Mean Energy Difference from Baseline")
        #plt.ylim(0.18, 0.65)
        plt.tight_layout()
        plt.legend()
        plt.savefig(f"{vis_path}/energy2_per_layer_MISMATCHBASELINE_{exp_name}_{model_text}.pdf", dpi=300, bbox_inches='tight')
        plt.close()


