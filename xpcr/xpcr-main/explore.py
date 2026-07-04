import pickle
with open('/Users/sarthakwadhawan/Documents/data/UTA/axpcr/xpcr/xpcr-main/results/baselines.pkl', 'rb') as f:
    data = pickle.load(f)

import pandas as pd
df = pd.DataFrame(data)
df.head()
df.describe()