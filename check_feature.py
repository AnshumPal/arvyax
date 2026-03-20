import pandas as pd

df = pd.read_csv('data/processed/features.csv')
print(f'Shape: {df.shape}')
print(f'Has tfidf: {any("tfidf" in c for c in df.columns)}')
print(f'tfidf count: {sum(1 for c in df.columns if "tfidf" in c)}')
print(f'First 5 cols: {df.columns[:5].tolist()}')
print(f'Last 5 cols: {df.columns[-5:].tolist()}')
print(f'\ny distribution:')
print(df['emotional_state_enc'].value_counts())