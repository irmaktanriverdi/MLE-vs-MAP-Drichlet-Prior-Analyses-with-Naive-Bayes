import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from naive_bayes import NaiveBayesClassifier, preprocess, count_zero_probability_words

def load_data():
    """
    Loads the SMS Spam Collection dataset from huggingface.
    """
    dataset = load_dataset("ucirvine/sms_spam")
    df = pd.DataFrame(dataset['train'])
    X = df['sms'].values
    y = df['label'].values
    return X, y, len(df)

def experiment_1(X_train, X_test, y_train, y_test):
    """
    Experiment 1: Full dataset MLE vs MAP comparison.
    Trains both on 80% test on 20%, reports metrics.
    """
    print("=== Experiment 1: MLE vs MAP Full Dataset ===")
    
    # Train MLE
    mle_clf = NaiveBayesClassifier(method="mle")
    mle_clf.fit(X_train, y_train)
    y_pred_mle = mle_clf.predict(X_test)
    
    # Train MAP
    map_clf = NaiveBayesClassifier(method="map", alpha=1.0)
    map_clf.fit(X_train, y_train)
    y_pred_map = map_clf.predict(X_test)
    
    metrics = []
    for name, pred in [("MLE", y_pred_mle), ("MAP", y_pred_map)]:
        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, pred, average='weighted', zero_division=0)
        metrics.append({"Method": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1})
        
    df_metrics = pd.DataFrame(metrics)
    print(df_metrics.to_string(index=False))
    print("\n")
    return mle_clf, map_clf

def experiment_2(X_train, X_test, y_train, y_test):
    """
    Experiment 2: alpha sensitivity analysis on MAP.
    Train with alpha values, plot F1 vs alpha.
    """
    print("=== Experiment 2: Alpha Sensitivity (MAP) ===")
    alphas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    f1_scores = []
    
    for alpha in alphas:
        map_clf = NaiveBayesClassifier(method="map", alpha=alpha)
        map_clf.fit(X_train, y_train)
        y_pred = map_clf.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        f1_scores.append(f1)
        print(f"Alpha {alpha:5.2f}: F1 = {f1:.4f}")
        
    os.makedirs('results', exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(alphas, f1_scores, marker='o', linestyle='-', color='b')
    plt.xscale('log')
    plt.xlabel('Alfa (Log Ölçeği)')
    plt.ylabel('F1 Skoru (Ağırlıklı)')
    plt.title('Deney 2: MAP F1 Skoru vs Alfa')
    plt.grid(True)
    plt.savefig('results/alpha_vs_f1.png')
    plt.close()
    print("Saved plot to results/alpha_vs_f1.png\n")

def experiment_3(X_train, X_test, y_train, y_test, total_data_len):
    """
    Experiment 3: Training size experiment.
    Train both MLE and MAP with alpha=1.0 on training sizes of 10%, 20%, 30%, 50% and 80%, 
    plot both F1 curves on the same graph.
    """
    print("=== Experiment 3: Training Size ===")
    sizes = [0.1, 0.2, 0.3, 0.5, 0.8]
    f1_mle = []
    f1_map = []
    
    # Ensure test size is 20% by using our X_test and just subsetting X_train
    # size is the fraction of total data to use for training
    for size in sizes:
        num_samples = int(size * total_data_len)
        # Handle the edge case where size is 80%, we use the full X_train since it's exactly 80%
        num_samples = min(num_samples, len(X_train))
        
        X_sub = X_train[:num_samples]
        y_sub = y_train[:num_samples]
        
        # MLE
        mle_clf = NaiveBayesClassifier(method="mle")
        mle_clf.fit(X_sub, y_sub)
        pred_mle = mle_clf.predict(X_test)
        f1_mle.append(f1_score(y_test, pred_mle, average='weighted', zero_division=0))
        
        # MAP
        map_clf = NaiveBayesClassifier(method="map", alpha=1.0)
        map_clf.fit(X_sub, y_sub)
        pred_map = map_clf.predict(X_test)
        f1_map.append(f1_score(y_test, pred_map, average='weighted', zero_division=0))
        
        print(f"Size {int(size*100)}% (N={num_samples}) - MLE F1: {f1_mle[-1]:.4f}, MAP F1: {f1_map[-1]:.4f}")
        
    plt.figure(figsize=(8, 5))
    sizes_pct = [int(s * 100) for s in sizes]
    plt.plot(sizes_pct, f1_mle, marker='o', label='MLE')
    plt.plot(sizes_pct, f1_map, marker='s', label='MAP (alfa=1.0)')
    plt.xlabel('Kullanılan Toplam Veri Oranı (%)')
    plt.ylabel('F1 Skoru (Ağırlıklı)')
    plt.title('Deney 3: F1 Skoru vs Eğitim Verisi Büyüklüğü')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/training_size_vs_f1.png')
    plt.close()
    print("Saved plot to results/training_size_vs_f1.png\n")

def experiment_4(mle_clf, map_clf, X_test):
    """
    Experiment 4: Zero probability analysis.
    Count unique test words with zero probability under MLE, show 10 example words, 
    show how MAP resolves these with a table comparing probabilities side by side.
    """
    print("=== Experiment 4: Zero Probability Analysis ===")
    zero_count = count_zero_probability_words(mle_clf, X_test)
    print(f"Total unique test words with zero probability under MLE: {zero_count}")
    
    zero_prob_words = []
    for message in X_test:
        tokens = preprocess(message)
        for token in tokens:
            if token in mle_clf.vocab_index:
                word_idx = mle_clf.vocab_index[token]
                if np.any(np.isneginf(mle_clf.log_word_likelihoods_[word_idx, :])):
                    if token not in zero_prob_words:
                        zero_prob_words.append(token)
                        
    examples = zero_prob_words[:10]
    print(f"10 Example Zero-Probability Words: {examples}")
    
    table_data = []
    for w in examples:
        if w in mle_clf.vocab_index and w in map_clf.vocab_index:
            idx_mle = mle_clf.vocab_index[w]
            idx_map = map_clf.vocab_index[w]
            
            for idx_c, c in enumerate(mle_clf.classes):
                # Using np.exp to get real probabilities from log-probabilities
                prob_mle = np.exp(mle_clf.log_word_likelihoods_[idx_mle, idx_c])
                prob_map = np.exp(map_clf.log_word_likelihoods_[idx_map, idx_c])
                
                # Assume 0 is ham, 1 is spam for readability
                class_name = "spam" if c == 1 else "ham"
                
                table_data.append({
                    "Word": w,
                    "Class": class_name,
                    "MLE Prob": f"{prob_mle:.6e}",
                    "MAP Prob": f"{prob_map:.6e}"
                })
                
    df_table = pd.DataFrame(table_data)
    print("\nHow MAP resolves these zero probabilities:")
    print(df_table.to_string(index=False))
    print("\n")

def main():
    X, y, total_len = load_data()
    # 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    mle_clf, map_clf = experiment_1(X_train, X_test, y_train, y_test)
    experiment_2(X_train, X_test, y_train, y_test)
    experiment_3(X_train, X_test, y_train, y_test, total_len)
    experiment_4(mle_clf, map_clf, X_test)

if __name__ == "__main__":
    main()
