import streamlit as st
import pdfplumber
import docx
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------
# Helper Functions
# -------------------------
def clean_text(text):
    if not text:
        return ""
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"RT|cc", " ", text)
    text = re.sub(r"#\S+", "", text)
    text = re.sub(r"@\S+", " ", text)
    text = re.sub(r"[^\x00-\x7f]", " ", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()

def extract_text_from_pdf(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return " ".join([para.text for para in doc.paragraphs])

def extract_skills(text, skill_vocab):
    text_clean = clean_text(text)
    return {skill.lower() for skill in skill_vocab if skill.lower() in text_clean}

def extract_certificates_from_text(text, cert_vocab):
    text_clean = clean_text(text)
    return {cert.lower() for cert in cert_vocab if cert.lower() in text_clean}

def compute_match(resume_text, job_text, skill_vocab, cert_vocab):
    resume_text_clean = clean_text(resume_text)
    job_text_clean = clean_text(job_text)
    
    resume_skills = extract_skills(resume_text_clean, skill_vocab)
    job_skills = extract_skills(job_text_clean, skill_vocab)
    skill_score = len(resume_skills.intersection(job_skills)) / (len(job_skills) or 1)
    
    resume_certs = extract_certificates_from_text(resume_text_clean, cert_vocab)
    job_certs = extract_certificates_from_text(job_text_clean, cert_vocab)
    cert_bonus = len(resume_certs.intersection(job_certs)) / (len(job_certs) or 1)
    
    vectorizer = TfidfVectorizer(stop_words='english')
    vectorizer.fit([resume_text_clean, job_text_clean])
    text_sim = cosine_similarity(vectorizer.transform([resume_text_clean]), vectorizer.transform([job_text_clean]))[0,0]
    
    final_score = 0.6*skill_score + 0.3*text_sim + 0.1*cert_bonus
    
    return {
        "resume_skills": resume_skills,
        "job_skills": job_skills,
        "skill_score": round(skill_score,2),
        "text_similarity": round(text_sim,2),
        "certificates_matched": resume_certs.intersection(job_certs),
        "certificate_bonus": round(cert_bonus,2),
        "final_score": round(final_score,2)
    }

# -------------------------
# Streamlit UI
# -------------------------
st.title("🤖 AI Resume Matcher")

# ---- Resume Upload ----
st.header("1️⃣ Upload Resumes")
uploaded_resumes = st.file_uploader(
    "Upload Resumes (PDF/DOCX)", type=['pdf', 'docx'], accept_multiple_files=True, key="resume_upload"
)

resume_texts = []
if uploaded_resumes:
    for file in uploaded_resumes:
        if file.type == "application/pdf":
            text = extract_text_from_pdf(file)
        else:
            text = extract_text_from_docx(file)
        resume_texts.append({"filename": file.name, "text": text})
    st.success(f"✅ {len(resume_texts)} resumes uploaded successfully!")

# ---- Certificate Upload ----
st.header("2️⃣ Upload Certificates")
uploaded_certs = st.file_uploader(
    "Upload Certificates (PDF/DOCX)", type=['pdf', 'docx'], accept_multiple_files=True, key="cert_upload"
)

certificates = []
if uploaded_certs:
    for file in uploaded_certs:
        if file.type == "application/pdf":
            text = extract_text_from_pdf(file)
        else:
            text = extract_text_from_docx(file)
        certificates.extend([c.strip().lower() for c in re.split(r",|\n", text) if c.strip()])

if certificates:
    st.success(f"✅ {len(certificates)} certificates added")
    st.write(certificates)

# ---- Job Description ----
st.header("3️⃣ Paste Job Description or Use Sample for AI Field")

default_ai_jd = """We are looking for an AI Engineer skilled in Python, Machine Learning, Deep Learning, TensorFlow, and NLP. 
Experience with LLMs, PyTorch, Hugging Face, data preprocessing, and deploying ML models on AWS or Docker is a plus.
Strong background in algorithms, data science, and cloud-based ML pipelines preferred."""

job_description = st.text_area("Paste the Job Description Here", value=default_ai_jd, height=200)

# ---- Skill Vocabulary ----
skill_vocab = [
    "python", "sql", "machine learning", "deep learning", "nlp", "computer vision", 
    "tensorflow", "pytorch", "hugging face", "transformers", "data science", "ai",
    "aws", "docker", "kubernetes", "openai", "langchain", "llm", "mlops", "neural networks"
]

# ---- Compute Match ----
if resume_texts and job_description:
    results = []
    for resume in resume_texts:
        res = compute_match(resume['text'], job_description, skill_vocab, certificates)
        res['filename'] = resume['filename']
        results.append(res)
    
    st.header("📊 Resume Match Scores")
    st.dataframe(results)

    top_resume = max(results, key=lambda x: x['final_score'])
    st.subheader("🏆 Top Matched Resume")
    st.markdown(f"""
    **Filename:** {top_resume['filename']}  
    **Final Score:** {top_resume['final_score']:.2f}  
    **Skills Matched:** {', '.join(top_resume['resume_skills'].intersection(top_resume['job_skills']))}  
    **Certificates Matched:** {', '.join(top_resume['certificates_matched']) if top_resume['certificates_matched'] else 'None'}
    """)


