import chardet
import csv

exp_files = ['exp_data/stimuli_exp1_final.csv',
             'exp_data/stimuli_exp2_opnieuw.csv',
             'exp_data/stimuli_too_exp1.csv',
             'exp_data/stimuli_too_exp2.csv']

exp_files = [exp_files[-1]]

for exp_file in exp_files:
    with open(exp_file, 'rb') as f:
        result = chardet.detect(f.read())
    print(result)

# {'encoding': 'UTF-8-SIG', 'confidence': 1.0, 'language': ''}
# {'encoding': 'utf-8', 'confidence': 0.99, 'language': ''}
# {'encoding': 'utf-8', 'confidence': 0.99, 'language': ''}
# {'encoding': 'ISO-8859-1', 'confidence': 0.73, 'language': ''}

    # with open('test_' + exp_file.split('/')[1], 'w') as f:
    #     with open(exp_file, 'r', encoding='utf-8') as original_file:
    #         content = original_file.read()
    #         f.write(content)

    # for the last one utf-8 doesn't work
    with open('test_' + exp_file.split('/')[1], 'w') as f:
        with open(exp_file, 'r', encoding='ISO-8859-1') as original_file:
            content = original_file.read()
            f.write(content)