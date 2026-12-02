# probe the critical position to see which obj it is dominantly encoding/representing for prediction
# maybe over timestamps? as the sentence unfolds? 
# probe to predict mismatch?

import random
from transformers import GPT2Tokenizer, GPT2Model, GPT2LMHeadModel
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict, Counter
import json
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix



class Probe(torch.nn.Module):
    def __init__(self, input_dim, num_classes):
        super(Probe, self).__init__()
        self.linear = torch.nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)

class RepsDataset(torch.utils.data.Dataset):
    def __init__(self, reps, labels):
        self.reps = reps
        self.labels = labels

    def __len__(self):
        return len(self.reps)

    def __getitem__(self, idx):
        return self.reps[idx], self.labels[idx]

model_name = 'yhavinga/gpt2-medium-dutch'
# model_name = 'yhavinga/gpt2-large-dutch'
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name, output_attentions=True, output_hidden_states=True)
model.eval()

exp_file_dict = {'exp1_opnieuw': 'exp_data/stimuli_exp1_final.csv'}
model_names = [model_name]
label2int = {"MA_MA": 0, "MA_MI": 1, "MI_MA": 2, "MI_MI": 3}
int2label = {0: "MA_MA", 1: "MA_MI", 2: "MI_MA", 3: "MI_MI"}

# set seed for randomization
seeds = [42, 0, 2, 8, 2026, 17, 99, 123]

for seed in seeds:
    print(f"Running probe with seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    for exp_name in exp_file_dict:

        print(f"Processing experiment: {exp_name}")

        for model_name in model_names:
            print(f"Processing model: {model_name}")
            model_text = model_name.replace("/", "_")
            with open(f'{model_text}_hiddenrep_criticalnext/hidden_representation_criticalNEXT_{model_text}_{exp_name}.json', 'r') as f:
                last_reps = json.load(f)

            # with next token it's higher acc, the one below is lower
            # with open(f'{model_text}/hidden_representation_critical_{model_text}_{exp_name}.json', 'r') as f:
            #     last_reps = json.load(f)

            model_probe = Probe(input_dim=model.config.n_embd, num_classes=4)
            criterion = torch.nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model_probe.parameters(), lr=2e-3)
            # optimizer = torch.optim.Adam(model_probe.parameters(), lr=1e-2)
            bs = 4
            epochs = 40

            # create dataset to train on
            qs = []
            for stim_type in last_reps:
                for q in last_reps[stim_type]:
                    qs.append(q)

            qs = list(set(qs)) # unique qs
            # shuffle qs and use 80% as train and 20% as test
            np.random.shuffle(qs)
            qs_train = qs[:int(0.8*len(qs))]
            qs_test = qs[int(0.8*len(qs)):]
            assert len(qs_train) + len(qs_test) == len(qs)

            dataset_train = []
            dataset_test = []
            labels_train = []
            labels_test = []
            for stim_type in last_reps:
                for q in last_reps[stim_type]:
                    rep = last_reps[stim_type][q]
                    if q in qs_train:
                        dataset_train.append(rep)
                        labels_train.append(label2int[stim_type])
                    else:
                        dataset_test.append(rep)
                        labels_test.append(label2int[stim_type])

            # to check label distribution
            print(f"Label distribution in train set: {Counter(labels_train)}")
            print(f"Label distribution in test set: {Counter(labels_test)}")
            # random baseline accuracy
            random_acc = max(Counter(labels_test).values()) / len(labels_test)
            print(f"Random baseline accuracy: {random_acc:.4f}")

            dataset_train = torch.tensor(dataset_train, dtype=torch.float32)
            labels_train = torch.tensor(labels_train, dtype=torch.long)
            dataset_test = torch.tensor(dataset_test, dtype=torch.float32)
            labels_test = torch.tensor(labels_test, dtype=torch.long)

            train_data = RepsDataset(dataset_train, labels_train)
            test_data = RepsDataset(dataset_test, labels_test)

            train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=bs, shuffle=True)
            train_dataloader_nobatch = torch.utils.data.DataLoader(train_data, batch_size=1, shuffle=False)
            test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=1, shuffle=False)

            best_loss = float('inf')
            best_acc = 0.0

            for epoch in range(epochs):
                model_probe.train()
                loss_epoch = 0.0
                for batch_reps, batch_labels in train_dataloader:
                    outputs = model_probe(batch_reps)
                    loss = criterion(outputs, batch_labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                model_probe.eval()
                # evaluate on train set
                correct = 0
                total = 0
                with torch.no_grad():
                    for batch_reps, batch_labels in train_dataloader_nobatch:
                        outputs = model_probe(batch_reps)
                        accs = (torch.argmax(outputs, dim=1) == batch_labels).float()
                        correct += accs.sum().item()
                        total += batch_labels.size(0)
                acc = correct / total
                print(f"Epoch {epoch+1}/{epochs} - Train Accuracy: {acc:.4f}")

                # evaluate on test set
                # evaluate on test set
                correct = 0
                total = 0
                all_preds_test = []
                all_labels_test = []
                with torch.no_grad():
                    for batch_reps, batch_labels in test_dataloader:
                        outputs = model_probe(batch_reps)
                        preds = torch.argmax(outputs, dim=1)
                        all_preds_test.extend(preds.tolist())
                        all_labels_test.extend(batch_labels.tolist())
                        accs = (preds == batch_labels).float()
                        correct += accs.sum().item()
                        total += batch_labels.size(0)
                acc_test = correct / total
                print(f"Epoch {epoch + 1}/{epochs} - Test Accuracy: {acc_test:.4f}\n")
                print("Test Confusion Matrix:")
                print("Test Confusion Matrix:")
                label_names = [int2label[i] for i in range(4)]
                cm = confusion_matrix(all_labels_test, all_preds_test, labels=list(range(4)))
                # print header
                print(f"{'':>8} " + " ".join(f"{l:>8}" for l in label_names))
                for i, row in enumerate(cm):
                    print(f"{label_names[i]:>8} " + " ".join(f"{v:>8}" for v in row))

                if acc_test > best_acc:
                    best_acc = acc_test

            print(f"Best Test Accuracy for seed {seed}: {best_acc:.4f}\n")
