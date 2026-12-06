import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from utils.eval_analysis_utils import evaluate_predictions as ev
P, OUT = f'{HERE}/predictions', f'{HERE}/results'
os.makedirs(OUT, exist_ok=True)
BASE, FT = 'qwen-0.5b-instruct', 'qwen-0.5b-instruct-ft-lora'
MODELS = [('0-shot', BASE), ('LoRA', FT)]
def load(folder, m, f=0): return json.load(open(f'{P}/{folder}/{m}_0-shot_{f}.json'))
def acc(p, idx): return sum(p[str(i)]['predicted_label'] == p[str(i)]['label'] for i in idx) / len(idx)
def fold0(folder, m):
    r = ev(f'{P}/{folder}', m, '0-shot', print_results=False)['0']; return r['accuracy'], r['f1']

# 1) Main comparison: 5-fold cross-validation on SST-2
rows = []
for name, m, ins in [('Qwen-0.5B 0-shot', BASE, '0-shot'), ('Qwen-0.5B few-shot (1 ex/class)', BASE, 'few-shot'),
                     ('Qwen-0.5B + LoRA (lr 2e-4)', FT, '0-shot')]:
    r = ev(f'{P}/prompt1seed0', m, ins, print_results=False)
    a = [v['accuracy'] for v in r.values()]; f = [v['f1'] for v in r.values()]
    rows.append({'model': name, 'accuracy': f'{np.mean(a):.3f} ± {np.std(a, ddof=1):.3f}',
                 'macro-F1': f'{np.mean(f):.3f} ± {np.std(f, ddof=1):.3f}', 'runs': f'{len(a)} folds'})
for name, a, s in [('Project 2: E&P 50d', .7838, .0033), ('Project 2: E&P 300d', .8638, .0030),
                   ('Project 2: LSTM 50d', .8814, .0026), ('Project 2: LSTM 300d', .9302, .0030)]:
    rows.append({'model': name, 'accuracy': f'{a:.3f} ± {s:.3f}', 'macro-F1': '-', 'runs': '5 seeds x 5 folds'})
main = pd.DataFrame(rows)

# 2) LoRA learning rate (fold 0)
lr = pd.DataFrame([{'learning rate': n, 'accuracy': round(fold0(d, FT)[0], 4), 'macro-F1': round(fold0(d, FT)[1], 4)}
                   for n, d in [('5e-5', 'lora-lr5e-5'), ('2e-4', 'prompt1seed0'), ('1e-3', 'lora-lr1e-3'), ('3e-3', 'lora-lr3e-3')]])

# 3) Out-of-domain: SST-2 fold 0 vs Yelp
ood = pd.DataFrame([{'model': n, 'SST-2 fold 0 (in-domain)': round(fold0('prompt1seed0', m)[0], 4),
                     'Yelp (out-of-domain)': round(fold0('ood_yelp', m)[0], 4)} for n, m in MODELS])

# 4) Typo stress test (only the sentences that received typos)
pairs = json.load(open(f'{HERE}/data/stress_typos_pairs.json'))
ch = [i for i, p in enumerate(pairs) if p['clean'] != p['typos']]
typo_rows = []
for n, m in MODELS:
    c, t = load('stress_clean', m), load('stress_typos', m)
    typo_rows.append({'model': n, 'clean': round(acc(c, ch), 4), 'typos': round(acc(t, ch), 4),
                      'drop': round(acc(c, ch) - acc(t, ch), 4),
                      'prediction changed': round(sum(c[str(i)]['predicted_label'] != t[str(i)]['predicted_label'] for i in ch) / len(ch), 4)})
typos = pd.DataFrame(typo_rows)

tables = {'main_cv': main, 'lora_learning_rate': lr, 'ood_yelp': ood, 'typos': typos}

# 5) Paraphrase consistency (only once the paraphrase predictions exist)
pj = f'{HERE}/data/paraphrases/DipperParaphraser/0/paraphrases.json'
if os.path.exists(pj) and os.path.exists(f'{P}/paraphrases/{BASE}_0-shot_0.json'):
    para = json.load(open(pj)); prow = []
    for n, m in MODELS:
        orig, pp = load('prompt1seed0', m), load('paraphrases', m)
        o = [orig[str(x['original_order_idx'])]['predicted_label'] for x in para]
        q = [pp[str(i)]['predicted_label'] for i in range(len(para))]
        g = [x['label'] for x in para]
        prow.append({'model': n, 'acc original': round(np.mean([a == b for a, b in zip(o, g)]), 4),
                     'acc paraphrased': round(np.mean([a == b for a, b in zip(q, g)]), 4),
                     'same prediction': round(np.mean([a == b for a, b in zip(o, q)]), 4)})
    tables['paraphrases'] = pd.DataFrame(prow)

for name, df in tables.items():
    df.to_csv(f'{OUT}/{name}.csv', index=False)
    print(f'\n### {name}\n' + df.to_markdown(index=False))
print(f'\nSaved CSV files to {OUT}/')
