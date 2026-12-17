"""Exploration (not used as predictors in the primary analysis): distribution of history fields by diagnosis."""
import os
import pandas as pd
S = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'data', 'proc', 'subjects.csv'))
print(pd.crosstab(S.condition, S.effect_of_alcohol_on_tremor))
print(pd.crosstab(S.condition, S.appearance_in_kinship))
print(S.groupby('condition').age.describe().round(1))
print(pd.crosstab(S.condition, S.gender))
