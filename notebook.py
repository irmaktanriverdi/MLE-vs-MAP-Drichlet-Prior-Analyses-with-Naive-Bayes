import json

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Naive Bayes Classifier: MLE vs MAP\n",
            "\n",
            "This notebook explores the differences between Maximum Likelihood Estimation (MLE) and Maximum A Posteriori (MAP) estimation for a Multinomial Naive Bayes spam classifier.\n",
            "\n",
            "## Mathematical Foundations\n",
            "\n",
            "### Maximum Likelihood Estimation (MLE)\n",
            "In MLE, the probability of a word given a class is computed as the raw frequency of the word in that class. It maximizes the likelihood of the training data.\n",
            "$$ P_{MLE}(w|c) = \\frac{\\text{count}(w, c)}{\\sum_{w'} \\text{count}(w', c)} $$\n",
            "where $\\text{count}(w, c)$ is the number of times word $w$ appears in messages of class $c$.\n",
            "\n",
            "### Maximum A Posteriori (MAP)\n",
            "MLE can assign a probability of zero to words not seen in the training data for a specific class. MAP avoids this by introducing a Dirichlet prior (often called Laplace smoothing when $\\alpha=1$). This assumes every word appears $\\alpha$ times before we even see the data.\n",
            "$$ P_{MAP}(w|c) = \\frac{\\text{count}(w, c) + \\alpha}{\\sum_{w'} \\text{count}(w', c) + \\alpha \\cdot |V|} $$\n",
            "where $|V|$ is the size of the vocabulary (number of unique words) and $\\alpha$ represents the prior belief or pseudo-count."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from datasets import load_dataset\n",
            "from sklearn.model_selection import train_test_split\n",
            "\n",
            "# Import from our custom module\n",
            "from naive_bayes import NaiveBayesClassifier, preprocess, count_zero_probability_words\n",
            "import experiments"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Data Loading and Exploration\n",
            "We load the SMS Spam Collection dataset and explore the class distributions and message lengths."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "dataset = load_dataset(\"ucirvine/sms_spam\")\n",
            "df = pd.DataFrame(dataset['train'])\n",
            "df['length'] = df['sms'].apply(len)\n",
            "\n",
            "plt.figure(figsize=(12, 5))\n",
            "\n",
            "# Class distribution plot\n",
            "plt.subplot(1, 2, 1)\n",
            "sns.countplot(x='label', data=df)\n",
            "plt.title('Class Distribution (0=Ham, 1=Spam)')\n",
            "\n",
            "# Message length plot\n",
            "plt.subplot(1, 2, 2)\n",
            "sns.histplot(data=df, x='length', hue='label', bins=50, kde=True)\n",
            "plt.title('Message Length by Class')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Preprocessing\n",
            "We define a preprocessing function that lowercases the text, removes punctuation, and splits by whitespace."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "sample_text = \"Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's\"\n",
            "processed_text = preprocess(sample_text)\n",
            "\n",
            "print(\"Original text:\")\n",
            "print(sample_text)\n",
            "print(\"\\nProcessed text:\")\n",
            "print(processed_text)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. MLE and MAP Walkthrough with a Toy Example\n",
            "Let's create a small 3-message dataset to observe MLE and MAP manually."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X_toy = np.array([\n",
            "    \"Win free money\",      # Spam\n",
            "    \"Call me now\",         # Ham\n",
            "    \"Win this call now\"    # Spam\n",
            "])\n",
            "y_toy = np.array([1, 0, 1])\n",
            "\n",
            "# We have a test message that contains 'free', which is only seen in Spam.\n",
            "# It also contains 'now', seen in both, and 'me', seen only in Ham.\n",
            "X_test_toy = np.array([\"Call free money\"])\n",
            "\n",
            "print(\"Training Data:\")\n",
            "for text, label in zip(X_toy, y_toy):\n",
            "    print(f\"Class {'Spam' if label==1 else 'Ham'}: {text}\")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### MLE Walkthrough\n",
            "With MLE, any word not seen in the training data for a class gets a zero probability. Let's trace it."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "mle_toy = NaiveBayesClassifier(method=\"mle\")\n",
            "mle_toy.fit(X_toy, y_toy)\n",
            "\n",
            "print(f\"Vocabulary: {mle_toy.vocabulary}\\n\")\n",
            "\n",
            "# Looking at probabilities\n",
            "for word in preprocess(X_test_toy[0]):\n",
            "    if word in mle_toy.vocab_index:\n",
            "        word_idx = mle_toy.vocab_index[word]\n",
            "        prob_ham = np.exp(mle_toy.log_word_likelihoods_[word_idx, 0])\n",
            "        prob_spam = np.exp(mle_toy.log_word_likelihoods_[word_idx, 1])\n",
            "        print(f\"P({word} | Ham)  = {prob_ham:.4f}\")\n",
            "        print(f\"P({word} | Spam) = {prob_spam:.4f}\")\n",
            "        print(\"-\" * 30)\n",
            "\n",
            "print(\"\\nMLE Prediction for 'Call free money':\")\n",
            "print(\"Predicted Class:\", mle_toy.predict(X_test_toy))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### MAP Walkthrough\n",
            "By introducing $\\alpha=1.0$, MAP shifts probabilities so no word has 0 probability, resolving the underflow/zero-prob issue."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "map_toy = NaiveBayesClassifier(method=\"map\", alpha=1.0)\n",
            "map_toy.fit(X_toy, y_toy)\n",
            "\n",
            "print(\"MAP (alpha=1.0) Probability adjustments:\\n\")\n",
            "for word in preprocess(X_test_toy[0]):\n",
            "    if word in map_toy.vocab_index:\n",
            "        word_idx = map_toy.vocab_index[word]\n",
            "        prob_ham = np.exp(map_toy.log_word_likelihoods_[word_idx, 0])\n",
            "        prob_spam = np.exp(map_toy.log_word_likelihoods_[word_idx, 1])\n",
            "        print(f\"P({word} | Ham)  = {prob_ham:.4f}\")\n",
            "        print(f\"P({word} | Spam) = {prob_spam:.4f}\")\n",
            "        print(\"-\" * 30)\n",
            "\n",
            "print(\"\\nMAP Prediction for 'Call free money':\")\n",
            "print(\"Predicted Class:\", map_toy.predict(X_test_toy))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Experiments on the Full Dataset\n",
            "Now we will run all four experiments on the real SMS Spam Dataset."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "X, y, total_len = experiments.load_data()\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Experiment 1: MLE vs MAP (Full Dataset)\n",
            "Comparing the evaluation metrics for both methods across the entire dataset."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "mle_clf, map_clf = experiments.experiment_1(X_train, X_test, y_train, y_test)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Experiment 2: Alpha Sensitivity (MAP)\n",
            "Evaluating how the choice of $\\alpha$ impacts the F1 score."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "experiments.experiment_2(X_train, X_test, y_train, y_test)\n",
            "\n",
            "# Show the inline plot\n",
            "from IPython.display import Image, display\n",
            "display(Image(filename='results/alpha_vs_f1.png'))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Experiment 3: Training Size Impact\n",
            "Comparing MLE and MAP across various training sizes."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "experiments.experiment_3(X_train, X_test, y_train, y_test, total_len)\n",
            "\n",
            "# Show the inline plot\n",
            "display(Image(filename='results/training_size_vs_f1.png'))"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Experiment 4: Zero Probability Analysis\n",
            "Examining the zero-probability words under MLE and demonstrating how MAP smooths them."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "experiments.experiment_4(mle_clf, map_clf, X_test)"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Discussion\n",
            "\n",
            "### Findings\n",
            "1. **Zero-Probability Handling:** MLE suffers significantly from the zero-probability problem. When an unseen word appears in the test set, MLE assigns a $0$ probability (or $-\\infty$ in log-space), completely overriding other terms and corrupting the prediction. MAP smoothly handles this by setting a floor value controlled by $\\alpha$.\n",
            "2. **Small Datasets vs Large Datasets:** As seen in Experiment 3, MAP greatly outperforms MLE in low-resource settings. MLE's lack of smoothing makes it overfit to the observed vocabulary. With a majority of vocabulary missing at training time, MAP provides a safe fallback prior. At larger sizes, MLE catches up, but MAP stays consistently better or equal.\n",
            "3. **Choice of Alpha:** Our sensitivity test indicates that smaller to mid values of $\\alpha$ (like 0.1 to 1.0) provide the best regularization, though the ideal value can vary by corpus size and noise level.\n",
            "\n",
            "### When to use MLE vs MAP\n",
            "* **MLE** is straightforward but should generally be avoided for real-world text classification unless you use a heavily curtailed vocabulary or have nearly infinite training data guaranteeing all words appear in all classes.\n",
            "* **MAP** (with Laplace or Dirichlet smoothing) should be the **default choice** for Naive Bayes text classification. It ensures stability, handles Out-Of-Vocabulary phenomena reliably across classes, and significantly improves generalization to novel data."
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("notebook.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print("Notebook generated successfully!")
