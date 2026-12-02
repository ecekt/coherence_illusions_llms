import json
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import numpy as np
import csv
import os

# remove plot top and right spines
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

vis_path = "plots_rep_space_CRITICALNEXT_figsize"
if not os.path.exists(vis_path):
    os.makedirs(vis_path)

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv',}
                # 'exp2_opnieuw': 'exp_data/stimuli_exp2_opnieuw.csv',
                # 'exp1_too': 'exp_data/stimuli_too_exp1.csv',
                # 'exp2_too': 'exp_data/stimuli_too_exp2_encoding_ISO88591.csv'}

model_names = [#'yhavinga/gpt-neo-125M-dutch',
                   'yhavinga/gpt2-medium-dutch',
                 #  'yhavinga/gpt2-large-dutch',
                 #  'yhavinga/gpt-neo-1.3B-dutch',
                 #  'GroNLP/gpt2-small-dutch'
                   ]


# # debug
# exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'}
# model_names = ['yhavinga/gpt-neo-125M-dutch', 'yhavinga/gpt2-medium-dutch', 'yhavinga/gpt2-large-dutch']

for exp_name in exp_file_dict:

    print(f"Processing experiment: {exp_name}")

    for model_name in model_names:
        print(f"Processing model: {model_name}")
        model_text = model_name.replace("/", "_")
        with open(f'{model_text}_hiddenrep_criticalnext/hidden_representation_criticalNEXT_{model_text}_{exp_name}.json', 'r') as f:
            last_reps = json.load(f)

        embeds_full = []
        stimtypes_full = []

        embeds_mima = []
        embeds_mimi = []
        embeds_mami = []
        embeds_mama = []

        for stim_type in last_reps:
            for q in last_reps[stim_type]:
                rep = last_reps[stim_type][q]
                embeds_full.append(rep)
                stimtypes_full.append(stim_type)
                if stim_type == "MI_MA":
                    embeds_mima.append(rep)
                elif stim_type == "MI_MI":
                    embeds_mimi.append(rep)
                elif stim_type == "MA_MI":
                    embeds_mami.append(rep)
                elif stim_type == "MA_MA":
                    embeds_mama.append(rep)

        # embeds = np.asarray(embeds)
        # embeds = StandardScaler().fit_transform(embeds)
        #
        # embeds_diff_mima_mimi = np.asarray(embeds_mima) - np.asarray(embeds_mimi)
        # embeds_diff_mima_mami = np.asarray(embeds_mima) - np.asarray(embeds_mami)
        # embeds_diff_mima_mama = np.asarray(embeds_mima) - np.asarray(embeds_mama)
        # stim_types_mima_mimi = ["MI_MA - MI_MI"] * len(embeds_diff_mima_mimi)
        # stim_types_mima_mami = ["MI_MA - MA_MI"] * len(embeds_diff_mima_mami)
        # stim_types_mima_mama = ["MI_MA - MA_MA"] * len(embeds_diff_mima_mama)
        #
        # embeds = np.concatenate([embeds_diff_mima_mimi, embeds_diff_mima_mami, embeds_diff_mima_mama], axis=0)
        # stimtypes = stim_types_mima_mimi + stim_types_mima_mami + stim_types_mima_mama

        embeds_diff_mama_mima = np.asarray(embeds_mama) - np.asarray(embeds_mima)
        embeds_diff_mama_mimi = np.asarray(embeds_mama) - np.asarray(embeds_mimi)
        embeds_diff_mama_mami = np.asarray(embeds_mama) - np.asarray(embeds_mami)
        stim_types_mama_mima = ["MA_MA - MI_MA"] * len(embeds_diff_mama_mima)
        stim_types_mama_mimi = ["MA_MA - MI_MI"] * len(embeds_diff_mama_mimi)
        stim_types_mama_mami = ["MA_MA - MA_MI"] * len(embeds_diff_mama_mami)

        embeds = np.concatenate([embeds_diff_mama_mima, embeds_diff_mama_mimi, embeds_diff_mama_mami], axis=0)
        stimtypes = stim_types_mama_mima + stim_types_mama_mimi + stim_types_mama_mami

        # plot tsne
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
        tsne_results = tsne.fit_transform(embeds)

        plt.figure(figsize=(5,4))
        unique_stimtypes = list(sorted(set(stimtypes)))
        # plot each stimtype with a different color
        for stim_type in unique_stimtypes:
            indices = [i for i, s in enumerate(stimtypes) if s == stim_type]
            plt.scatter(tsne_results[indices, 0], tsne_results[indices, 1], label=stim_type, alpha=1.0)

        plt.legend(loc='best')
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.tight_layout()
        plt.savefig(f"{vis_path}/plot_tsne_{model_text}_{exp_name}.pdf", dpi=300, bbox_inches='tight')
        plt.close()


        # # also pca
        pca = PCA(n_components=2)
        pca_results = pca.fit_transform(embeds)

        plt.figure(figsize=(5,4))
        for stim_type in unique_stimtypes:
            indices = [i for i, s in enumerate(stimtypes) if s == stim_type]
            plt.scatter(pca_results[indices, 0], pca_results[indices, 1], label=stim_type, alpha=1.0)

        plt.legend(loc='best')
        plt.xlabel('PCA Component 1')
        plt.ylabel('PCA Component 2')
        plt.tight_layout()
        plt.savefig(f"{vis_path}/plot_pca_{model_text}_{exp_name}.pdf", dpi=300, bbox_inches='tight')
        plt.close()

        # 3d pca
        pca_3d = PCA(n_components=3)
        pca_results_3d = pca_3d.fit_transform(embeds)

        fig = plt.figure(figsize=(5,4))
        ax = fig.add_subplot(111, projection='3d')
        for stim_type in unique_stimtypes:
            indices = [i for i, s in enumerate(stimtypes) if s == stim_type]
            ax.scatter(pca_results_3d[indices, 0], pca_results_3d[indices, 1], pca_results_3d[indices, 2], label=stim_type, alpha=1.0)

        ax.set_xlabel('PCA Component 1')
        ax.set_ylabel('PCA Component 2')
        ax.set_zlabel('PCA Component 3')
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(f"{vis_path}/plot_pca_3d_{model_text}_{exp_name}.pdf", dpi=300, bbox_inches='tight')
        plt.close()

        # 3d pca on full embeddings
        pca_3d_full = PCA(n_components=3)
        pca_results_3d_full = pca_3d_full.fit_transform(embeds_full)

        fig = plt.figure(figsize=(5,4))
        ax = fig.add_subplot(111, projection='3d')
        unique_stimtypes_full = list(sorted(set(stimtypes_full)))
        for stim_type in unique_stimtypes_full:
            indices = [i for i, s in enumerate(stimtypes_full) if s == stim_type]
            ax.scatter(pca_results_3d_full[indices, 0], pca_results_3d_full[indices, 1], pca_results_3d_full[indices, 2], label=stim_type, alpha=1.0)

        ax.set_xlabel('PCA Component 1')
        ax.set_ylabel('PCA Component 2')
        ax.set_zlabel('PCA Component 3')
        plt.legend(loc='best')
        plt.tight_layout()
        plt.savefig(f"{vis_path}/plot_pca_3d_full_{model_text}_{exp_name}.pdf", dpi=300, bbox_inches='tight')
        plt.close()
