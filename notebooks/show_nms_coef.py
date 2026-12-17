"""Print the largest questionnaire coefficients with item texts."""
import json, os
import pandas as pd
R = os.path.join(os.path.dirname(__file__), '..')
C = pd.read_csv(os.path.join(R, 'outputs', 'tables', 'analysis_nms_coef.csv'))
q = json.load(open(os.path.join(R, 'data', 'raw', 'questionnaire', 'questionnaire_response_001.json'), encoding='utf-8'))
t = {f"nms_{int(i['link_id']):02d}": i['text'] for i in q['item']}; t['nms_sum'] = 'SUM'
for task in ('PD_DD', 'PD_HC'):
    c = C[C.task == task].set_index('item').coef.sort_values(); print(task)
    for k, v in list(c.items())[:4] + list(c.items())[-6:]: print(f'{v:+.3f}  {k}  {t[k]}')
