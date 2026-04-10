import numpy as np
import string
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def preprocess(text):
    """
    Lowercases, removes punctuation, tokenizes by whitespace,
    and removes common English stop words.
    
    Args:
        text (str): The text message to process.
        
    Returns:
        list: A list of tokens.
    """
    if not isinstance(text, str):
        return []
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    return [word for word in tokens if word not in ENGLISH_STOP_WORDS]

def build_bow(messages, vocabulary):
    """
    Builds a bag-of-words count matrix as a numpy array.
    
    Args:
        messages (list or array-like): A sequence of text messages.
        vocabulary (list): The list of words in the vocabulary.
        
    Returns:
        np.ndarray: A 2D array of token counts.
    """
    vocab_index = {word: i for i, word in enumerate(vocabulary)}
    bow_matrix = np.zeros((len(messages), len(vocabulary)), dtype=int)
    
    for i, message in enumerate(messages):
        tokens = preprocess(message)
        for token in tokens:
            if token in vocab_index:
                bow_matrix[i, vocab_index[token]] += 1
                
    return bow_matrix

def count_zero_probability_words(model, X_test):
    """
    Counts how many unique test words have zero probability under MLE.
    
    Args:
        model (NaiveBayesClassifier): The fitted Naive Bayes model.
        X_test (list or array-like): Test messages.
        
    Returns:
        int: Number of unique test words that have zero probability in at least one class.
    """
    zero_prob_words = set()
    for message in X_test:
        tokens = preprocess(message)
        for token in tokens:
            if token in model.vocab_index:
                word_idx = model.vocab_index[token]
                # If word has zero probability in any class, it is a zero-probability word
                if np.any(np.isneginf(model.log_word_likelihoods_[word_idx, :])):
                    zero_prob_words.add(token)
    return len(zero_prob_words)

class NaiveBayesClassifier:
    """
    Multinomial Naive Bayes spam classifier implemented from scratch.
    """
    def __init__(self, method="mle", alpha=1.0):
        """
        Args:
            method (str): "mle" for Maximum Likelihood Estimation, 
                          "map" for Maximum A Posteriori.
            alpha (float): Dirichlet prior smoothing parameter for MAP. defaults to 1.0.
        """
        if method not in ["mle", "map"]:
            raise ValueError("Method must be 'mle' or 'map'.")
        self.method = method
        self.alpha = alpha
        
        self.vocabulary = []
        self.vocab_index = {}
        self.classes = []
        self.log_class_priors_ = None
        self.log_word_likelihoods_ = None
        
    def fit(self, X, y):
        """
        Builds vocabulary, computes class priors P(spam) and P(ham) using MLE, 
        and computes word likelihoods based on the selected method.
        
        Args:
            X (list or array-like): Training text messages.
            y (list or array-like): Corresponding class labels.
        """
        X_list = list(X)
        y_list = list(y)
        
        # Build vocabulary
        vocab_set = set()
        for message in X_list:
            vocab_set.update(preprocess(message))
            
        self.vocabulary = sorted(list(vocab_set))
        self.vocab_index = {word: i for i, word in enumerate(self.vocabulary)}
        vocab_size = len(self.vocabulary)
        
        self.classes = np.unique(y_list)
        num_classes = len(self.classes)
        
        self.log_class_priors_ = np.zeros(num_classes)
        word_counts = np.zeros((vocab_size, num_classes))
        total_words_in_class = np.zeros(num_classes)
        total_messages = len(y_list)
        
        for idx_c, c in enumerate(self.classes):
            X_c = [X_list[i] for i in range(total_messages) if y_list[i] == c]
            
            # MLE for class prior
            self.log_class_priors_[idx_c] = np.log(len(X_c) / total_messages)
            
            # Count appearances
            for message in X_c:
                tokens = preprocess(message)
                for token in tokens:
                    if token in self.vocab_index:
                        word_idx = self.vocab_index[token]
                        word_counts[word_idx, idx_c] += 1
                        total_words_in_class[idx_c] += 1
                        
        self.log_word_likelihoods_ = np.zeros((vocab_size, num_classes))
        
        if self.method == "mle":
            # MLE: raw frequencies with no smoothing as count(word,class) / total_words_in_class
            with np.errstate(divide='ignore'):
                likelihoods = word_counts / total_words_in_class
                self.log_word_likelihoods_ = np.log(likelihoods)
                
            # Track and log zero-probability words
            zero_prob_count = np.sum(np.isneginf(self.log_word_likelihoods_))
            print(f"MLE Fit: Logged {zero_prob_count} zero-probability word-class combinations.")
            
        elif self.method == "map":
            # MAP: Dirichlet prior smoothing
            numerator = word_counts + self.alpha
            denominator = total_words_in_class + self.alpha * vocab_size
            self.log_word_likelihoods_ = np.log(numerator / denominator)

    def predict(self, X):
        """
        Classifies each message using log-probabilities to avoid underflow.
        
        Args:
            X (list or array-like): Text messages.
            
        Returns:
            np.ndarray: Predicted class labels.
        """
        X_list = list(X)
        predictions = []
        
        for message in X_list:
            tokens = preprocess(message)
            log_probs = np.copy(self.log_class_priors_)
            
            for token in tokens:
                if token in self.vocab_index:
                    word_idx = self.vocab_index[token]
                    log_probs += self.log_word_likelihoods_[word_idx, :]
                    
            best_idx = np.argmax(log_probs)
            predictions.append(self.classes[best_idx])
            
        return np.array(predictions)
