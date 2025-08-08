import os
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, login_user, login_required, logout_user, current_user, UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

# Plagiarism detection imports
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

from models import db, User, History

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key'  # Replace with a real secret key
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

UPLOAD_FOLDER = 'uploads'
PRELOADED_FOLDER = 'preloaded_data'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Load SBERT model once
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def load_preloaded_docs():
    docs = []
    filenames = []
    for file in os.listdir(PRELOADED_FOLDER):
        if file.endswith('.txt'):
            with open(os.path.join(PRELOADED_FOLDER, file), 'r', encoding='utf-8') as f:
                docs.append(f.read())
                filenames.append(file)
    return docs, filenames

def calculate_average_top_n(similarities):
    sorted_sims = sorted(similarities, reverse=True)
    max_sim = sorted_sims[0] if sorted_sims else 0

    if max_sim >= 60:
        top_n = 2
    elif max_sim >= 40:
        top_n = 3
    else:
        top_n = min(4, len(sorted_sims))

    avg_score = sum(sorted_sims[:top_n]) / top_n if top_n > 0 else 0
    return round(avg_score, 2), top_n

@app.route('/')
def home():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        existing_user = User.query.filter(
            (User.username == username) | (User.email == email)
        ).first()
        if existing_user:
            flash("Username or email already exists.", "danger")
            return render_template('register.html')
        hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
        user = User(username=username, email=email, password=hashed_pw)
        db.session.add(user)
        db.session.commit()
        flash('Registration successful! You can now log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)   # <-- This is the key line!
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid email or password.', 'danger')
            return render_template('login.html')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    if request.method == 'POST':
        old_password = request.form['old_password']
        new_password = request.form['new_password']
        if not check_password_hash(current_user.password, old_password):
            flash('Old password is incorrect.', 'danger')
        elif len(new_password) < 6:
            flash('New password must be at least 6 characters.', 'danger')
        else:
            current_user.password = generate_password_hash(new_password)
            db.session.commit()
            flash('Password changed successfully!', 'success')
    return render_template('profile.html')

@app.route('/dashboard')
@login_required
def dashboard():
    history = History.query.filter_by(user_id=current_user.id).order_by(History.timestamp.desc()).all()
    total_uploads = len(history)
    avg_similarity = round(sum(h.similarity_score for h in history) / total_uploads, 2) if total_uploads > 0 else 0
    return render_template(
        'dashboard.html',
        user=current_user,
        history=history,
        total_uploads=total_uploads,
        avg_similarity=avg_similarity
    )



@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash("No file part", "danger")
            return redirect(request.url)

        file = request.files['file']
        if file.filename == '':
            flash("No selected file", "danger")
            return redirect(request.url)

        comparison_type = request.form.get('comparison_type', 'Cosine Similarity')
        uploaded_text = file.read().decode('utf-8')
        preloaded_texts, preloaded_filenames = load_preloaded_docs()

        # Cosine Similarity
        all_docs = preloaded_texts + [uploaded_text]
        tfidf_vectorizer = TfidfVectorizer()
        tfidf_matrix = tfidf_vectorizer.fit_transform(all_docs)
        cosine_similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])[0] * 100

        # Semantic Similarity
        uploaded_embedding = sbert_model.encode(uploaded_text, convert_to_tensor=True)
        semantic_similarities = [
            float(util.pytorch_cos_sim(uploaded_embedding, sbert_model.encode(doc, convert_to_tensor=True))[0]) * 100
            for doc in preloaded_texts
        ]

        similarity_details = []
        for fname, cos_sim, sem_sim in zip(preloaded_filenames, cosine_similarities, semantic_similarities):
            similarity_details.append({
                'filename': fname,
                'cosine_similarity': round(cos_sim, 2),
                'semantic_similarity': round(sem_sim, 2)
            })

        # Choose which similarity score to use for overall plagiar
        if comparison_type == 'Cosine Similarity':
            selected_similarities = cosine_similarities
        else:
            selected_similarities = semantic_similarities

        plagiarism_score, top_n = calculate_average_top_n(selected_similarities)

        # --- Top 3 matches with key phrases ---
        
        sorted_indices = sorted(range(len(selected_similarities)), key=lambda i: selected_similarities[i], reverse=True)
        top_matches = []
        for idx in sorted_indices[:3]:
            match_text = preloaded_texts[idx]
           
            tfidf = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
            tfidf_matrix = tfidf.fit_transform([uploaded_text, match_text])
            feature_names = tfidf.get_feature_names_out()
            scores = (tfidf_matrix[0].toarray() * tfidf_matrix[1].toarray()).flatten()
            top_indices = scores.argsort()[::-1][:5]
            key_phrases = [feature_names[i] for i in top_indices if scores[i] > 0]
            top_matches.append({
                'filename': preloaded_filenames[idx],
                'similarity': round(selected_similarities[idx], 2),
                'key_phrases': key_phrases
            })

        # Save to history
        history_entry = History(
            user_id=current_user.id,
            filename=file.filename,
            comparison_method=comparison_type,
            similarity_score=plagiarism_score
        )
        db.session.add(history_entry)
        db.session.commit()

        return render_template(
            'result.html',
            plagiarism_score=plagiarism_score,
            similarity_details=similarity_details,
            top_matches=top_matches
        )
    return render_template('upload.html')
if __name__ == '__main__':
    app.run(debug=True)