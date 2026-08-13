import pandas as pd
import numpy as np

df = pd.read_csv('pain_dataset.csv')
signals = df.iloc[:, :-1].values
labels = df['Label'].values

# Binary: 0=no pain, others=pain
y = np.where(labels == 0, 0, 1)

# 5 simple features from your 136 signals
X = np.column_stack([
    signals.mean(axis=1),      # overall mean
    signals.std(axis=1),       # overall std  
    signals[:,0],              # first signal
    signals[:,1],              # second signal
    signals[:,2]               # third signal
])

# Manual train/test split
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

np.save('X_train.npy', X_train)
np.save('y_train.npy', y_train)
np.save('X_test.npy', X_test)
np.save('y_test.npy', y_test)

# Manual scaler (mean/std)
scaler_mean = X.mean(axis=0)
scaler_std = X.std(axis=0)
np.save('scaler_mean.npy', scaler_mean)
np.save('scaler_std.npy', scaler_std)

print(f"✅ Data ready! {len(X_train)} train, {len(X_test)} test samples")

