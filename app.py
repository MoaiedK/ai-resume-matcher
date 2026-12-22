from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

app = Flask(__name__)

def clean_text(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())

def calculate_match(resume_text, job_text):
    cleaned_resume = clean_text(resume_text)
    cleaned_job = clean_text(job_text)

    # حساب نسبة التشابه باستخدام TF-IDF و Cosine Similarity
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([cleaned_resume, cleaned_job])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    match_percentage = round(similarity * 100, 1)

    # استخراج الكلمات المفقودة من السيرة 
    job_words = set(vectorizer.build_analyzer()(cleaned_job))
    resume_words = set(vectorizer.build_analyzer()(cleaned_resume))
    missing_keywords = sorted(list(job_words - resume_words))[:12]

    return match_percentage, missing_keywords

@app.route("/", methods=["GET", "POST"])
def index():
    match_score = None
    missing_skills = []
    resume_text = ""
    job_text = ""

    if request.method == "POST":
        resume_text = request.form.get("resume", "")
        job_text = request.form.get("job_desc", "")
        if resume_text.strip() and job_text.strip():
            match_score, missing_skills = calculate_match(resume_text, job_text)

    return render_template(
        "index.html",
        match_score=match_score,
        missing_skills=missing_skills,
        resume_text=resume_text,
        job_text=job_text
    )

if __name__ == "__main__":
    app.run(debug=True)
