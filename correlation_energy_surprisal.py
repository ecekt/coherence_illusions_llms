from scipy.stats import spearmanr, pearsonr
import numpy as np
import os
import pandas as pd
from collections import defaultdict
import json

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv',
                #'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',
                #'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                #'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'
                 }

model_names = [#'yhavinga/gpt-neo-125M-dutch',
                   'yhavinga/gpt2-medium-dutch',
                   'yhavinga/gpt2-large-dutch',
                  # 'yhavinga/gpt-neo-1.3B-dutch',
                  # 'GroNLP/gpt2-small-dutch'
                   ]

for exp_name in exp_file_dict:

    print(f"Processing experiment: {exp_name}")

    for model_name in model_names:
        print(f"Processing model: {model_name}")
        model_text = model_name.replace("/", "_")

        file_surprisals = f"{model_text}/observed_surprisals_{model_text}_{exp_name}.csv"
        file_attention_entropy = f"{model_text}/attention_entropy_critical_{model_text}_{exp_name}.csv"
        with open(f"{model_text}/energy_critical_{model_text}_{exp_name}.json", 'r') as f:
            energy_dict = json.load(f)

        # df surprisals
        df_surprisals = pd.read_csv(file_surprisals)
        # attention entropy
        df_attention_entropy = pd.read_csv(file_attention_entropy)
        unique_stim_types = df_surprisals['Stimulus Type'].unique()

        for stim_type in unique_stim_types:
            surprisals = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Observed Surprisal'].values

            # last layer attention entropies, averaged across heads
            layer_max = df_attention_entropy['Layer'].max()
            # first average by heads
            attention_entropies = df_attention_entropy[(df_attention_entropy['Stimulus Type'] == stim_type) & (df_attention_entropy['Layer'] == layer_max)]
            # for each set id, average across heads
            attention_entropies_avg = attention_entropies.groupby('Set ID')['Attention Entropy'].mean().values

            # last layer energies
            set_ids = df_surprisals[df_surprisals['Stimulus Type'] == stim_type]['Set ID'].values
            energies = [energy_dict[stim_type][str(sid)][-1] for sid in set_ids if str(sid) in energy_dict[stim_type]]

            # corr
            corr, p_value = spearmanr(surprisals, attention_entropies_avg)
            print(f"Stimulus Type: {stim_type}, Spearman Correlation Surprisal vs. Att. Entropy: {corr:.4f}, p-value: {p_value:.4f}")

            corr, p_value = spearmanr(surprisals, energies)
            print(f"Stimulus Type: {stim_type}, Spearman Correlation Surprisal vs. Energy: {corr:.4f}, p-value: {p_value:.4f}")

            corr, p_value = spearmanr(attention_entropies_avg, energies)
            print(f"Stimulus Type: {stim_type}, Spearman Correlation Att. Entropy vs. Energy: {corr:.4f}, p-value: {p_value:.4f}")
    print("\n")

