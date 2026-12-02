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
import json


exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv',}
                # 'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',}
                # 'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                # 'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

marker = "opnieuw een"

minimal_pairs = []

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

            quartets[id][stim_type] = text

        # compare the qs in a given quartet/octet to find the target and distractor objects
        # do pairwise string comparison (can be first split)
        # for each pair, find the words that differ (keep the locations)
        for q in quartets:
            #print(f"Comparing sentences in quartet/octet {q}")
            for stim_type1 in quartets[q]:
                for stim_type2 in quartets[q]:
                    if stim_type1 == 'MI_MA' and stim_type2 == 'MA_MA':
                        # ONLY interested in the diff between these two now
                        text1 = quartets[q][stim_type1]
                        text2 = quartets[q][stim_type2]
                        words1 = text1.split()
                        words2 = text2.split()
                        diff_positions = [i for i in range(min(len(words1), len(words2))) if words1[i] != words2[i]]

                        if len(diff_positions) != 1:
                            continue

                        print(text1)
                        print(text2)

                        marker_idx = text1.find(marker)

                        # prefix up to and including "opnieuw een"
                        prefix = text1[:marker_idx + len(marker)]

                        # full continuations from text1 and text2 (from marker onward)
                        continuation1 = [words1[i] for i in diff_positions][0]
                        continuation2 = [words2[i] for i in diff_positions][0]

                        print(f"{q} comparing {stim_type1} and {stim_type2}: different words: {continuation1} vs {continuation2} at positions {diff_positions}")

                        print(f'continuations after "{marker}": "{continuation1}" vs "{continuation2}"')

                        # Build minimal pair sentences
                        sentence1 = prefix + " " + continuation1  # original text1 continuation
                        sentence2 = prefix + " " + continuation2  # text2's diff word substituted in

                        print("S1:", sentence1)
                        print("S2:", sentence2)

                        entry = {'prefix': prefix, 'continuation1': continuation1, 'continuation2': continuation2}

                        minimal_pairs.append(entry)
                        #
                        # if len(diff_positions) > 1:
                        #     print(f"  WARNING: More than one word differs between {stim_type1} and {stim_type2}, which may complicate identifying target and distractor objects.")

                        # if len(diff_positions) == 0:
                        #     print(f"{q} No differences found between {stim_type1} and {stim_type2}")

print(len(minimal_pairs))

with open('minimal_pairs_mima.json', 'w') as f:
    json.dump(minimal_pairs, f)

