import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import KBinsDiscretizer
from skimage.measure import block_reduce

print("Libraries imported successfully!")


# --- Task 2: Import Dataset ---
# Ensure 'ETTm1.csv' is in the same folder as your script
df = pd.read_csv('ETTm1.csv', parse_dates=['date'])
df.set_index('date', inplace=True)

# We will focus on the 'OT' (Oil Temperature) column
ts = df['OT']

print("\n✅ Task 2: Dataset loaded. First 5 rows:")
print(ts.head())


# --- Task 3: Truncate and Plot Data ---
ts_truncated = ts.head(200)

print("\n✅ Task 3: Data truncated to 200 points. Generating plot...")

plt.figure(figsize=(12, 6))
plt.plot(ts_truncated)
plt.title('Electricity Transformer Temperature (First 200 points)')
plt.xlabel('Time')
plt.ylabel('Oil Temperature (OT)')
plt.grid(True)
plt.show()


# --- Task 4: Discretize the Data ---
n_bins = 5
data_reshaped = ts_truncated.values.reshape(-1, 1)
discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile')
ts_discretized = discretizer.fit_transform(data_reshaped).flatten().astype(int)

print("\n✅ Task 4: Data discretized. First 10 values:")
print("Original:   ", ts_truncated.head(10).values.round(2))
print("Discretized:", ts_discretized[:10])


# --- Task 5: Create the Adjacency Matrix (Transition Counts) ---
adjacency_matrix = np.zeros((n_bins, n_bins))
for i in range(len(ts_discretized) - 1):
    current_state = ts_discretized[i]
    next_state = ts_discretized[i+1]
    adjacency_matrix[current_state, next_state] += 1
    
print("\n✅ Task 5: Adjacency Matrix (Counts):")
print(adjacency_matrix)

# --- Task 6: Calculate the Markov Matrix (Probabilities) ---
row_sums = adjacency_matrix.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1 # Avoid division by zero
markov_matrix = adjacency_matrix / row_sums

print("\n✅ Task 6: Markov Matrix (Probabilities):")
print(np.round(markov_matrix, 3))


# --- Task 7: Create the Markov Transition Field (MTF) ---
n_timesteps = len(ts_truncated)
mtf = np.zeros((n_timesteps, n_timesteps))

for i in range(n_timesteps):
    for j in range(n_timesteps):
        state_i = ts_discretized[i]
        state_j = ts_discretized[j]
        mtf[i, j] = markov_matrix[state_i, state_j]

print(f"\n✅ Task 7: MTF matrix created with shape: {mtf.shape}")


# --- Task 8: Visualize the Markov Transition Field ---
print("\n✅ Task 8 & 9: Generating MTF plots...")
plt.figure(figsize=(8, 8))
plt.imshow(mtf, cmap='rainbow', origin='lower', interpolation='nearest')
plt.title('Markov Transition Field (MTF) - 200x200')
plt.xlabel('Time Step')
plt.ylabel('Time Step')
plt.colorbar(label='Transition Probability')
plt.show()

# --- Task 9: Downsample the Markov Transition Field ---
downsampled_mtf = block_reduce(mtf, block_size=(5, 5), func=np.mean)
plt.figure(figsize=(7, 7))
plt.imshow(downsampled_mtf, cmap='rainbow', origin='lower', interpolation='nearest')
plt.title('Downsampled MTF (40x40)')
plt.xlabel('Aggregated Time Step')
plt.ylabel('Aggregated Time Step')
plt.colorbar(label='Average Transition Probability')
plt.show()


# --- Task 10: Plot Self-Transition Probabilities on Time Series Data ---
print("\n✅ Task 10: Generating final stability analysis plot...")
self_transition_probs = np.diag(markov_matrix)
stability_ts = [self_transition_probs[state] for state in ts_discretized]

fig, ax1 = plt.subplots(figsize=(15, 7))
color = 'tab:blue'
ax1.set_xlabel('Time Step')
ax1.set_ylabel('Oil Temperature (OT)', color=color)
ax1.plot(ts_truncated.values, color=color, label='Temperature')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Self-Transition Probability (Stability)', color=color)
ax2.plot(stability_ts, color=color, alpha=0.7, linestyle='--', label='Stability')
ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim(0, 1.1)

fig.tight_layout()
plt.title('Temperature vs. System Stability')
plt.grid(True)
plt.show()

print("\n🎉 Project script finished successfully! 🎉")