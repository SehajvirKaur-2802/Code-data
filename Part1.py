import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
from sklearn.naive_bayes import MultinomialNB
from sklearn.multiclass import OneVsRestClassifier
from sklearn import metrics
from sklearn.metrics import accuracy_score
from pandas.plotting import scatter_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn import metrics
import os
import seaborn as sns

print("📂 Current Working Directory:", os.getcwd())

try:
    resumeDataSet = pd.read_csv(r'C:\Users\HP\Desktop\Internship\UpdatedResumeDataSet.csv', encoding='utf-8')
    resumeDataSet['cleaned_resume'] = ''  # Add a new column for cleaned text
    print("✅ Dataset loaded successfully!")
    print("📊 First 5 rows of dataset:")
    print(resumeDataSet.head(7))
except FileNotFoundError:
    print("❌ Error: Dataset file not found. Check the path!")

print("\nℹ️ Dataset Info:")
print(resumeDataSet.info())
print("\nℹ️ Dataset Description:")
print(resumeDataSet.describe())
print ("Displaying the distinct categories of resume and the number of records belonging to each category:\n\n")
print (resumeDataSet['Category'].value_counts())

duplicates_all = resumeDataSet[resumeDataSet.duplicated(keep=False)]
print(duplicates_all)

import re
def cleanResume(resumeText):
    resumeText = re.sub('http\S+\s*', ' ', resumeText)  # remove URLs
    resumeText = re.sub('RT|cc', ' ', resumeText)  # remove RT and cc
    resumeText = re.sub('#\S+', '', resumeText)  # remove hashtags
    resumeText = re.sub('@\S+', '  ', resumeText)  # remove mentions
    resumeText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', resumeText)  # remove punctuations
    resumeText = re.sub(r'[^\x00-\x7f]',r' ', resumeText) 
    resumeText = re.sub('\s+', ' ', resumeText)  # remove extra whitespace
    return resumeText
    
resumeDataSet['cleaned_resume'] = resumeDataSet.Resume.apply(lambda x: cleanResume(x))

import nltk
from nltk.corpus import stopwords
import string
from wordcloud import WordCloud
oneSetOfStopWords = set(stopwords.words('english')+['``',"''"])
totalWords =[]
Sentences = resumeDataSet['Resume'].values
cleanedSentences = ""
for records in Sentences:
    cleanedText = cleanResume(records)
    cleanedSentences += cleanedText
    requiredWords = nltk.word_tokenize(cleanedText)
    for word in requiredWords:
        if word not in oneSetOfStopWords and word not in string.punctuation:
            totalWords.append(word)
    
wordfreqdist = nltk.FreqDist(totalWords)
mostcommon = wordfreqdist.most_common(50)
print(mostcommon)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack

requiredText = resumeDataSet['cleaned_resume'].values
requiredTarget = resumeDataSet['Category'].values

word_vectorizer = TfidfVectorizer(
    sublinear_tf=True,
    stop_words='english')
word_vectorizer.fit(requiredText)
WordFeatures = word_vectorizer.transform(requiredText)

print ("Feature completed .....")

X_train,X_test,y_train,y_test = train_test_split(WordFeatures,requiredTarget,random_state=42, test_size=0.2,
                                                 shuffle=True, stratify=requiredTarget)
print(X_train.shape)
print(X_test.shape)

import spacy
from spacy.matcher import Matcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy.sparse import hstack
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

nlp = spacy.load("en_core_web_sm") 

matcher = Matcher(nlp.vocab)

name_pattern = [{"POS": "PROPN"}, {"POS": "PROPN"}]
matcher.add("NAME_PATTERN", [name_pattern])



from spacy.pipeline import EntityRuler
ruler = nlp.add_pipe("entity_ruler", before="ner")
skill_patterns = [
    {"label": "SKILL", "pattern": "machine learning"},
    {"label": "SKILL", "pattern": "data analysis"},
    {"label": "SKILL", "pattern": "python"},
    {"label": "SKILL", "pattern": "aws"},
   
]
ruler.add_patterns(skill_patterns)


EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{2,3}\)|\d{2,3})[-.\s]?\d{3}[-.\s]?\d{4}\b")
DATE_REGEX = re.compile(r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4})\b")

def extract_email(text):
    return EMAIL_REGEX.findall(text)

def extract_phone(text):
    return PHONE_REGEX.findall(text)

def extract_dates(text):
    return DATE_REGEX.findall(text)


def extract_spacy_features(text):
    """
    Input: raw or cleaned resume text (string)
    Output: dict of extracted features
    """
    doc = nlp(text)
    feats = {}
    
    # Name via matcher
    matches = matcher(doc)
    name = None
    for match_id, start, end in matches:
        span = doc[start:end]
        name = span.text
        break
    feats["name"] = name
    
    # Emails, phones, dates
    feats["emails"] = extract_email(text)
    feats["phones"] = extract_phone(text)
    feats["dates"] = extract_dates(text)
   
    skills = set()
    for ent in doc.ents:
        if ent.label_ == "SKILL":
            skills.add(ent.text.lower())
    feats["skill_list"] = list(skills)
    feats["num_skills"] = len(skills)
    
    DEGREE_KEYWORDS = ["bachelor", "master", "phd", "degree", "university", "college", "m.sc", "b.sc", "mba"]
    edu_snippets = []
    for sent in doc.sents:
        sl = sent.text.lower()
        if any(deg in sl for deg in DEGREE_KEYWORDS):
            edu_snippets.append(sent.text.strip())
    feats["education_snippets"] = edu_snippets
    feats["num_edu_snippets"] = len(edu_snippets)
    
   
    EXP_KEYWORDS = ["experience", "worked", "responsible", "led", "managed", "intern"]
    exp_snippets = []
    for sent in doc.sents:
        sl = sent.text.lower()
        if any(kw in sl for kw in EXP_KEYWORDS):
            exp_snippets.append(sent.text.strip())
    feats["experience_snippets"] = exp_snippets
    feats["num_exp_snippets"] = len(exp_snippets)
    
    if exp_snippets:
        feats["avg_exp_len"] = np.mean([len(s.split()) for s in exp_snippets])
    else:
        feats["avg_exp_len"] = 0.0
    
    return feats



def build_feature_matrix(df, text_col="cleaned_resume"):
    """
    Given a dataframe with a text column (cleaned resume),
    extract spaCy features and return a combined feature matrix.
    Returns:
      X_combined: sparse / dense matrix
      feat_names: list of feature names (for dense ones)
    """
   
    vectorizer = TfidfVectorizer(sublinear_tf=True, stop_words='english')
    X_tfidf = vectorizer.fit_transform(df[text_col].values)
    print(f"TF-IDF matrix: {X_tfidf.shape}")
    
  
    spacy_feats = [extract_spacy_features(txt) for txt in df[text_col].values]
    

    num_skills = np.array([f["num_skills"] for f in spacy_feats]).reshape(-1, 1)
    num_edu = np.array([f["num_edu_snippets"] for f in spacy_feats]).reshape(-1, 1)
    num_exp = np.array([f["num_exp_snippets"] for f in spacy_feats]).reshape(-1, 1)
    avg_exp_len = np.array([f["avg_exp_len"] for f in spacy_feats]).reshape(-1, 1)
    
  
    X_numeric = np.hstack([num_skills, num_edu, num_exp, avg_exp_len])
    print("Numeric features shape:", X_numeric.shape)
    
    from scipy import sparse
    X_numeric_sparse = sparse.csr_matrix(X_numeric)
    X_combined = hstack([X_tfidf, X_numeric_sparse])
    
    
    return X_combined, vectorizer, spacy_feats


def train_and_evaluate(df, target_col="Category"):
  
    X, vectorizer, spacy_feats = build_feature_matrix(df, text_col="cleaned_resume")
    y = df[target_col].values
    
  
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("Shapes:", X_train.shape, X_test.shape)
    
   
    clf = MultinomialNB()
    clf.fit(X_train, y_train)
    

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("Accuracy:", acc)
    print("Classification report:")
    print(classification_report(y_test, y_pred))
    
    return clf, vectorizer, spacy_feats


if __name__ == "__main__":
    df = pd.read_csv(r"C:\Users\HP\Desktop\Internship\UpdatedResumeDataSet.csv", encoding='utf-8')
    
    def cleanResume(resumeText):
        resumeText = re.sub('http\S+\s*', ' ', resumeText)
        resumeText = re.sub('RT|cc', ' ', resumeText)
        resumeText = re.sub('#\S+', '', resumeText)
        resumeText = re.sub('@\S+', '  ', resumeText)
        resumeText = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', resumeText)
        resumeText = re.sub(r'[^\x00-\x7f]',r' ', resumeText)
        resumeText = re.sub('\s+', ' ', resumeText)
        return resumeText
    
    df['cleaned_resume'] = df['Resume'].apply(lambda x: cleanResume(str(x)))
    

    clf, vectorizer, spacy_feats = train_and_evaluate(df, target_col="Category")

    import re
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nlp = spacy.blank("en")  

def extract_skills_simple(text, skill_vocab):
    text_lower = text.lower()
    skills = set()
    for skill in skill_vocab:
        if skill.lower() in text_lower:
            skills.add(skill.lower())
    return skills

def compute_skill_match_score(resume_skills, job_skills):
    resume = set(resume_skills)
    job = set(job_skills)
    if not job:
        return 0.0, []
    intersection = resume.intersection(job)
    union = resume.union(job)
    jaccard = len(intersection) / len(union)
    missing = list(job - resume)
    return jaccard, missing

def compute_text_embedding_similarity(vec_res, vec_job):
    sim = cosine_similarity(vec_res, vec_job)
    return sim[0, 0]

def compute_match_score_resume_to_job(resume_text, job_text, vectorizer, skill_vocab):
    resume_skills = extract_skills_simple(resume_text, skill_vocab)
    job_skills = extract_skills_simple(job_text, skill_vocab)
    skill_score, missing_skills = compute_skill_match_score(resume_skills, job_skills)
    vec_res = vectorizer.transform([resume_text])
    vec_job = vectorizer.transform([job_text])
    text_sim = compute_text_embedding_similarity(vec_res, vec_job)
    α, β = 0.6, 0.4
    final_score = α * skill_score + β * text_sim
    return {
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "skill_score": skill_score,
        "text_sim": text_sim,
        "final_score": final_score,
        "missing_skills": missing_skills
    }


resume_text = """
Experienced data scientist with skills in Python, SQL, machine learning, and data visualization.
Worked on predictive modeling, feature engineering, and deploying models using AWS.
"""

job_text = """
We are seeking a data scientist proficient in Python, machine learning, deep learning, AWS, Docker, and TensorFlow.
Responsibilities include building neural networks, data pipelines, and deploying on cloud infrastructure.
"""

vectorizer = TfidfVectorizer(stop_words='english')
vectorizer.fit([resume_text, job_text])

skill_vocab = ["Python", "SQL", "machine learning", "deep learning", "AWS", "Docker", "TensorFlow"]

result = compute_match_score_resume_to_job(resume_text, job_text, vectorizer, skill_vocab)

import pprint
pprint.pprint(result)




