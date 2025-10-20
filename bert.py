# Import necessary libraries
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from scipy.sparse import hstack
import numpy as np

# 1. Load a pre-trained sentence transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. Example texts
resume_text = "Experienced data scientist with skills in Python, SQL, machine learning, and data visualization."
job_text = "Seeking a data scientist proficient in Python, machine learning, deep learning, AWS, Docker, and TensorFlow."

# 3. Encode the texts
resume_embedding = model.encode([resume_text])
job_embedding = model.encode([job_text])

# 4. Compute cosine similarity
similarity_score = cosine_similarity(resume_embedding, job_embedding)[0][0]
print(f"Cosine Similarity: {similarity_score:.4f}")

# 5. Example: combine this similarity with other feature matrices
# (Assume X_tfidf and X_numeric already exist and y_train is your label vector)
# For demonstration, we’ll create fake ones:

from scipy.sparse import csr_matrix

# Dummy feature matrices
X_tfidf = csr_matrix(np.random.rand(5, 10))   # 5 samples, 10 tf-idf features
X_numeric = csr_matrix(np.random.rand(5, 3))  # 5 samples, 3 numeric features
y_train = np.array([0, 1, 0, 1, 1])           # dummy labels

# Create a similarity feature for each sample (here using same similarity for simplicity)
similarity_feature = np.full((X_tfidf.shape[0], 1), similarity_score)

# Convert to sparse matrix
similarity_feature_sparse = csr_matrix(similarity_feature)

# 6. Combine all features
X_combined = hstack([X_tfidf, X_numeric, similarity_feature_sparse])

# 7. Train a Naive Bayes classifier
clf = MultinomialNB()
clf.fit(X_combined, y_train)

print("Model trained successfully!")
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt
import numpy as np

def evaluate_model(clf, X_test, y_test, class_names=None):
    """
    Evaluate a classification model and print various metrics.
    
    Parameters:
        clf: trained classifier (must implement predict and predict_proba or decision_function)
        X_test: feature matrix for test data
        y_test: true labels for test data
        class_names: list of class names (optional, for nicer printing)
    """
    # 1. Predict labels
    y_pred = clf.predict(X_test)
    
    # 2. Basic metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("=== Classification Metrics ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}")
    
    # 3. Confusion matrix & classification report
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
    
    # 4. ROC / AUC (if binary or can be extended to multiclass)
    # Check if classifier supports probability predictions
    if hasattr(clf, "predict_proba"):
        try:
            y_proba = clf.predict_proba(X_test)
            # For binary case, take proba of positive class (class 1)
            if y_proba.shape[1] == 2:
                auc = roc_auc_score(y_test, y_proba[:, 1])
                print(f"\nROC AUC (binary): {auc:.4f}")
                
                # Optionally plot ROC curve
                fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                plt.figure()
                plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
                plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title("ROC Curve")
                plt.legend()
                plt.show()
            else:
                # Multiclass AUC (one-vs-rest)
                auc = roc_auc_score(y_test, y_proba, multi_class="ovr")
                print(f"\nROC AUC (multiclass, OVR): {auc:.4f}")
        except Exception as e:
            print("Could not compute ROC AUC:", e)
    else:
        print("Classifier does not support probability estimates (no predict_proba).")

