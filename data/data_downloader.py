import pandas as pd
import requests
import os

def download_reddit_dataset():
    """Télécharge le dataset Reddit depuis GitHub"""
    url = "https://raw.githubusercontent.com/Himanshu-1703/reddit-sentiment-analysis/refs/heads/main/data/reddit.csv"
    
    print("Téléchargement du dataset...")
    response = requests.get(url)
    
    # Créer le dossier si nécessaire
    os.makedirs('data/raw', exist_ok=True)
    
    # Sauvegarder
    with open('data/raw/reddit.csv', 'wb') as f:
        f.write(response.content)
    
    # Charger et afficher les stats
    df = pd.read_csv('data/raw/reddit.csv')
    
    print(f"Dataset téléchargé avec succès!")
    print(f"Nombre total de commentaires: {len(df)}")
    print(f"\nDistribution des sentiments:")
    print(df['category'].value_counts())
    
    return df

if __name__ == "__main__":
    download_reddit_dataset()