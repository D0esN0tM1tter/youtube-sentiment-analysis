import pandas as pd
import re
from sklearn.model_selection import train_test_split
import os

def clean_text(text : str):
    """Nettoie le texte en supprimant URLs, mentions, caractères spéciaux"""
    # Convertir en minuscules
    text = text.lower()
    
    # Supprimer URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    
    # Supprimer mentions (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Supprimer hashtags mais garder le texte
    text = re.sub(r'#(\w+)', r'\1', text)
    
    # Supprimer caractères spéciaux mais garder ponctuation de base
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?]', '', text)
    
    # Supprimer espaces multiples
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_data():
    """Prétraite les données et crée train/test split"""
    print("Chargement des données...")
    df = pd.read_csv('data/raw/reddit.csv')


    df = df.dropna(subset=['clean_comment'])
    
    # Nettoyer les textes
    print("Nettoyage des textes...")
    df['clean_text'] = df['clean_comment'].apply(clean_text)
    
    # Supprimer les textes vides
    df = df[df['clean_text'].str.len() > 0]
    
    # Renommer pour cohérence
    df = df.rename(columns={'category': 'label', 'clean_text': 'text'})
    df = df[['text', 'label']]
    
    # Analyse exploratoire
    print(f"\nStatistiques après nettoyage:")
    print(f"Nombre total: {len(df)}")
    print(f"\nDistribution des labels:")
    print(df['label'].value_counts())
    print(f"\nLongueur moyenne du texte: {df['text'].str.len().mean():.0f} caractères")
    
    # Train/test split
    print("\nCréation du split train/test (80/20)...")
    train_df, test_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42,
        stratify=df['label']
    )
    
    # Sauvegarder
    os.makedirs('data/processed', exist_ok=True)
    train_df.to_csv('data/processed/train.csv', index=False)
    test_df.to_csv('data/processed/test.csv', index=False)
    
    print(f"Données sauvegardées!")
    print(f"Train: {len(train_df)} samples")
    print(f"Test: {len(test_df)} samples")

if __name__ == "__main__":
    preprocess_data()