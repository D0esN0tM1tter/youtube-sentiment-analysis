import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import time

def train_model():
    """Entraîne le modèle de classification de sentiment"""
    
    # Charger les données
    print("Chargement des données...")
    train_df = pd.read_csv('data/processed/train.csv')
    test_df = pd.read_csv('data/processed/test.csv')
    
    X_train, y_train = train_df['text'], train_df['label']
    X_test, y_test = test_df['text'], test_df['label']
    
    # Vectorisation TF-IDF
    print("Vectorisation TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Entraînement
    print("Entraînement du modèle...")
    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train_vec, y_train)
    
    # Évaluation
    print("\nÉvaluation du modèle...")
    y_pred = model.predict(X_test_vec)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    print("\nRapport de classification:")
    print(classification_report(y_test, y_pred, 
                                target_names=['Négatif', 'Neutre', 'Positif']))
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Négatif', 'Neutre', 'Positif'],
                yticklabels=['Négatif', 'Neutre', 'Positif'])
    plt.title('Matrice de Confusion')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')
    plt.savefig('models/confusion_matrix.png')
    print("Matrice de confusion sauvegardée")
    
    # Test de performance (temps d'inférence)
    print("\n⏱Test de performance...")
    start = time.time()
    sample = X_test[:50]
    sample_vec = vectorizer.transform(sample)
    _ = model.predict(sample_vec)
    elapsed = (time.time() - start) * 1000
    print(f"Temps d'inférence pour 50 commentaires: {elapsed:.2f}ms")
    
    # Sauvegarder le modèle
    print("\ Sauvegarde du modèle...")
    joblib.dump(model, 'models/sentiment_model.joblib')
    joblib.dump(vectorizer, 'models/vectorizer.joblib')
    print("Modèle sauvegardé avec succès!")

if __name__ == "__main__":
    train_model()