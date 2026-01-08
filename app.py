from flask import Flask, render_template, request, redirect, url_for, flash, session, make_response, jsonify
from fpdf import FPDF
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import os
import pytesseract
from PIL import Image
from datetime import datetime
from collections import defaultdict
from train_model import train
from sqlalchemy import text

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

app = Flask(__name__)
app.config['SECRET_KEY'] = '7a2d1b9e4f5c3a8d9e2f1b4c6d8e0f2a3'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'

# [NEW] JWT Configuration
app.config["JWT_SECRET_KEY"] = "super-secret-jwt-key-change-this"  
jwt = JWTManager(app)

db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

MODEL_PATH = 'models/fake_job_model.pkl'
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None
    print("Warning: Model not found. Please run train_model.py first.")

# --- Database Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    
    # For Role Management and Last Login
    is_admin = db.Column(db.Boolean, default=False)
    last_login = db.Column(db.DateTime, default=datetime.now)
    
    history = db.relationship('PredictionHistory', backref='user', lazy=True)

class PredictionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    job_description = db.Column(db.Text, nullable=False)
    prediction = db.Column(db.String(50), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.now)
    feedback = db.Column(db.String(20), nullable=True)

# [NEW] Model for Flagged Posts
class FlaggedPost(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    job_description = db.Column(db.Text, nullable=False)
    # Default values since we are only extracting raw text
    job_title = db.Column(db.String(150), default="User Submitted Job") 
    company_profile = db.Column(db.String(150), default="Not Specified")
    prediction = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.now)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

def create_pie_chart(proba_real, proba_fake):
    labels = ['Real', 'Fake']
    sizes = [proba_real, proba_fake]
    colors = ['#4CAF50', '#F44336']
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors, textprops={'fontsize': 14, 'weight': 'bold'})
    ax.axis('equal')  
    ax.set_title('Fraud Probability', fontsize=16, fontweight='bold')
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close(fig)
    return image_base64

# --- Routes ---

@app.route('/')
def index():
    if current_user.is_authenticated:
        if current_user.is_admin:
            return redirect(url_for('admin_panel'))
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        # --- ADMIN LOGIN CHECK (Super Admin) ---
        if username == 'Admin' and password == 'JobCheck#1892':
            admin_user = User.query.filter_by(username='Admin').first()
            if not admin_user:
                # Create Super Admin if not exists
                admin_user = User(username='Admin', email='admin@internal.system', password=password, is_admin=True)
                db.session.add(admin_user)
            else:
                # Ensure existing Admin has admin rights
                admin_user.is_admin = True
                admin_user.last_login = datetime.now() # Update login time
            
            db.session.commit()
            login_user(admin_user)
            return redirect(url_for('admin_panel'))
        # -------------------------

        user = User.query.filter_by(username=username).first()
        if user and user.password == password:
            # Update Last Login for regular users
            user.last_login = datetime.now()
            db.session.commit()
            
            login_user(user)
            
            # Redirect based on role
            if user.is_admin:
                return redirect(url_for('admin_panel'))
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')          
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match!')
            return redirect(url_for('register'))

        existing_user = User.query.filter((User.username == username) | (User.email == email)).first()
        
        if existing_user:
            flash('Username or Email already exists')
        else:
            new_user = User(username=username, email=email, password=password)
            db.session.add(new_user)
            db.session.commit()
            login_user(new_user)
            return redirect(url_for('dashboard'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    prediction_text = None
    chart_url = None
    prediction_id = None
    input_text = ""  # Initialize to prevent errors on GET request
    
    if request.method == 'POST':
        if model is None:
            flash("Model not loaded. Please run train_model.py.")
            return render_template('dashboard.html')

        features = [
            request.form.get('title', ''),
            request.form.get('location', ''),
            request.form.get('company_profile', ''),
            request.form.get('requirements', ''),
            request.form.get('employment_type', ''),
            request.form.get('required_experience', ''),
            request.form.get('required_education', ''),
            request.form.get('industry', ''),
            request.form.get('salary_range', '')
        ]
        extracted_text = ""
        if 'job_image' in request.files:
            file = request.files['job_image']
            if file and file.filename != '':
                try:
                    img = Image.open(file.stream)
                    extracted_text = pytesseract.image_to_string(img)
                except Exception as e:
                    flash(f"Error reading image: {str(e)}")

        input_text = " ".join(features) + " " + extracted_text
        
        prediction_prob = model.predict_proba([input_text])[0]
        prob_real = prediction_prob[0]
        prob_fake = prediction_prob[1]
        
        is_fake = prob_fake > 0.5
        prediction_label = "Fake" if is_fake else "Real"
        prediction_text = "Potential FAKE Job!" if is_fake else "Likely REAL Job"
        confidence_val = max(prob_real, prob_fake) * 100
        chart_url = create_pie_chart(prob_real, prob_fake)

        snippet = input_text[:100] + "..." if len(input_text) > 100 else input_text
        new_history = PredictionHistory(
            user_id=current_user.id,
            job_description=snippet,
            prediction=prediction_label,
            confidence=confidence_val
        )
        db.session.add(new_history)
        db.session.commit()
        prediction_id = new_history.id

    # [UPDATED] Passing original_input to template for the Flag button
    return render_template('dashboard.html', 
                           prediction=prediction_text, 
                           chart_url=chart_url, 
                           prediction_id=prediction_id,
                           original_input=input_text)

@app.route('/history')
@login_required
def history():
    user_history = PredictionHistory.query.filter_by(user_id=current_user.id).order_by(PredictionHistory.timestamp.desc()).all()
    return render_template('history.html', history=user_history)

# --- ADMIN ROUTES ---

@app.route('/admin_panel')
@login_required
def admin_panel():
    # Security: Only allow users with is_admin=True
    if not current_user.is_admin:
        flash('Access Denied: Admins only.')
        return redirect(url_for('dashboard'))
    
    # Stats
    user_count = User.query.count()
    prediction_count = PredictionHistory.query.count()
    fake_count = PredictionHistory.query.filter_by(prediction='Fake').count()
    real_count = PredictionHistory.query.filter_by(prediction='Real').count()
    
    # User Database for Table
    all_users = User.query.all()

    # Fetch all history ordered by latest first
    all_history = PredictionHistory.query.order_by(PredictionHistory.timestamp.desc()).all()

    # --- NEW: Generate Daily Bar Chart (Styled) ---
    from collections import defaultdict
    
    # 1. Process Data
    daily_stats = defaultdict(lambda: {'Real': 0, 'Fake': 0})
    for item in all_history:
        date_str = item.timestamp.strftime('%Y-%m-%d')
        daily_stats[date_str][item.prediction] += 1
    
    # 2. Prepare Lists for Plotting (Sorted by Date)
    sorted_dates = sorted(daily_stats.keys())
    real_counts = [daily_stats[d]['Real'] for d in sorted_dates]
    fake_counts = [daily_stats[d]['Fake'] for d in sorted_dates]

    daily_chart_url = None
    if sorted_dates:
        # 3. Create Stacked Bar Chart
        fig, ax = plt.subplots(figsize=(10, 4))
        
        # Use numeric indices (0, 1, 2...) for x-axis to control spacing
        x_indices = range(len(sorted_dates))
        bar_width = 0.4
        
        # Colors: Emerald Green & Alizarin Red
        color_real = '#2ecc71'
        color_fake = '#e74c3c'
        
        # Plot using indices instead of date strings directly
        ax.bar(x_indices, real_counts, width=bar_width, label='Real', color=color_real)
        ax.bar(x_indices, fake_counts, width=bar_width, bottom=real_counts, label='Fake', color=color_fake)
        
        # --- FIX: Prevent single bars from becoming huge ---
        # Always reserve space for at least 5 bars (days)
        min_days_to_show = 5
        if len(sorted_dates) < min_days_to_show:
            # Extend the limit: -0.5 is the start edge, (5 - 0.5) is the end edge
            ax.set_xlim(-0.5, min_days_to_show - 0.5)
        # -------------------------------------------------

        # Styling
        ax.set_title('Daily Predictions (Real vs Fake)', fontsize=12, fontweight='bold', color='#333')
        ax.legend(frameon=True)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Map the numeric indices (0, 1, 2) back to Date Strings
        ax.set_xticks(x_indices)
        ax.set_xticklabels(sorted_dates, rotation=45)
        
        plt.tight_layout()

        # 4. Save to Base64
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        daily_chart_url = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)
    
    return render_template('admin.html', 
                           user_count=user_count, 
                           prediction_count=prediction_count, 
                           fake_count=fake_count,
                           real_count=real_count,
                           all_users=all_users,
                           all_history=all_history,
                           daily_chart_url=daily_chart_url)

@app.route('/promote/<int:user_id>')
@login_required
def promote_user(user_id):
    if not current_user.is_admin:
        return redirect(url_for('dashboard'))
        
    user_to_promote = User.query.get(user_id)
    if user_to_promote:
        user_to_promote.is_admin = True
        db.session.commit()
        flash(f'User {user_to_promote.username} promoted to Acting Admin.')
    return redirect(url_for('admin_panel'))

@app.route('/demote/<int:user_id>')
@login_required
def demote_user(user_id):
    if not current_user.is_admin:
        return redirect(url_for('dashboard'))
    
    if user_id == current_user.id:
        flash('Error: You cannot demote yourself.')
        return redirect(url_for('admin_panel'))
    
    user_to_demote = User.query.get(user_id)
    if user_to_demote:
        if user_to_demote.username == 'Admin':
            flash('Error: Super Admin cannot be demoted.')
        else:
            user_to_demote.is_admin = False
            db.session.commit()
            flash(f'User {user_to_demote.username} demoted to regular user.')
            
    return redirect(url_for('admin_panel'))

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        # STAGE 1: Verify Identity
        if 'verify_user' in request.form:
            username = request.form.get('username')
            email = request.form.get('email')

            # [Constraint] Super Admin password cannot be changed
            if username == 'Admin':
                flash("Action denied: Super Admin password cannot be reset.")
                return redirect(url_for('forgot_password'))

            user = User.query.filter_by(username=username, email=email).first()
            
            if user:
                # User found: Store ID in secure session and show Step 2
                session['reset_user_id'] = user.id
                return render_template('forgot_password.html', step=2)
            else:
                flash('Username and Email combination not found.')
                return redirect(url_for('forgot_password'))

        # STAGE 2: Update Password
        elif 'reset_password' in request.form:
            password = request.form.get('password')
            confirm_password = request.form.get('confirm_password')
            user_id = session.get('reset_user_id')

            if not user_id:
                flash('Session expired. Please try again.')
                return redirect(url_for('forgot_password'))

            if password != confirm_password:
                flash('Passwords do not match!')
                return render_template('forgot_password.html', step=2)

            # Update User
            user = User.query.get(user_id)
            if user:
                 # Double check Admin protection
                if user.username == 'Admin':
                    flash("Action denied.")
                else:
                    user.password = password
                    db.session.commit()
                    flash('Password updated successfully! Please login.')
            
            # Clear session security key
            session.pop('reset_user_id', None)
            return redirect(url_for('login'))

    # GET Request: Show Step 1
    return render_template('forgot_password.html', step=1)

# --- UPDATED EXPORT FUNCTION ---
@app.route('/export_report')
@login_required
def export_report():
    if not current_user.is_admin:
        return redirect(url_for('dashboard'))

    # 1. Fetch Data
    users = User.query.all()
    history = PredictionHistory.query.order_by(PredictionHistory.timestamp.desc()).all()
    stats = {
        'total_users': User.query.count(),
        'total_checks': PredictionHistory.query.count(),
        'fake': PredictionHistory.query.filter_by(prediction='Fake').count(),
        'real': PredictionHistory.query.filter_by(prediction='Real').count()
    }

    # 2. GENERATE BAR CHART (Same logic as admin_panel)
    daily_stats = defaultdict(lambda: {'Real': 0, 'Fake': 0})
    for item in history:
        date_str = item.timestamp.strftime('%Y-%m-%d')
        daily_stats[date_str][item.prediction] += 1
    
    sorted_dates = sorted(daily_stats.keys())
    real_counts = [daily_stats[d]['Real'] for d in sorted_dates]
    fake_counts = [daily_stats[d]['Fake'] for d in sorted_dates]

    chart_path = 'temp_export_chart.png'
    if sorted_dates:
        fig, ax = plt.subplots(figsize=(10, 4))
        x_indices = range(len(sorted_dates))
        bar_width = 0.4
        ax.bar(x_indices, real_counts, width=bar_width, label='Real', color='#2ecc71')
        ax.bar(x_indices, fake_counts, width=bar_width, bottom=real_counts, label='Fake', color='#e74c3c')
        min_days = 5
        if len(sorted_dates) < min_days:
            ax.set_xlim(-0.5, min_days - 0.5)
        ax.set_title('Daily Predictions (Real vs Fake)', fontsize=12, fontweight='bold', color='#333')
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.set_xticks(x_indices)
        ax.set_xticklabels(sorted_dates, rotation=45)
        plt.tight_layout()
        plt.savefig(chart_path, format='png')
        plt.close(fig)

    # 3. Initialize PDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    def clean(text):
        return str(text).encode('latin-1', 'replace').decode('latin-1')

    # --- Header & Stats ---
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(190, 10, txt="JobCheck Admin Report", ln=True, align='C')
    pdf.set_font("Arial", size=10)
    pdf.cell(190, 10, txt=f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align='C')
    pdf.ln(5)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(190, 10, txt="System Statistics", ln=True, align='L')
    pdf.set_font("Arial", size=10)
    pdf.cell(95, 8, txt=f"Total Users: {stats['total_users']}", ln=0)
    pdf.cell(95, 8, txt=f"Total Checks: {stats['total_checks']}", ln=1)
    pdf.cell(95, 8, txt=f"Fake Jobs Detected: {stats['fake']}", ln=0)
    pdf.cell(95, 8, txt=f"Real Jobs Verified: {stats['real']}", ln=1)
    pdf.ln(5)

    # --- Insert Bar Chart ---
    if os.path.exists(chart_path):
        pdf.image(chart_path, x=10, w=190)
        pdf.ln(5)
        os.remove(chart_path) # Cleanup

    # --- User Table (ALL Columns) ---
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(190, 10, txt="User Database", ln=True, align='L')
    
    pdf.set_font("Arial", 'B', 8)
    pdf.set_fill_color(240, 240, 240)
    # Added Last Login column
    pdf.cell(15, 8, "ID", 1, 0, 'C', 1)
    pdf.cell(45, 8, "Username", 1, 0, 'C', 1)
    pdf.cell(60, 8, "Email", 1, 0, 'C', 1)
    pdf.cell(40, 8, "Last Login", 1, 0, 'C', 1)
    pdf.cell(30, 8, "Role", 1, 1, 'C', 1)

    pdf.set_font("Arial", size=8)
    for u in users:
        role = "Admin" if u.is_admin else "User"
        last_login = u.last_login.strftime('%Y-%m-%d %H:%M') if u.last_login else "Never"
        pdf.cell(15, 8, str(u.id), 1)
        pdf.cell(45, 8, clean(u.username), 1)
        pdf.cell(60, 8, clean(u.email), 1)
        pdf.cell(40, 8, last_login, 1)
        pdf.cell(30, 8, role, 1, 1)
    pdf.ln(10)

    # --- History Table (ALL Columns) ---
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(190, 10, txt="Overall JobCheck History", ln=True, align='L')
    
    pdf.set_font("Arial", 'B', 7) # Smaller font to fit all cols
    # Added Time, Confidence, Feedback
    pdf.cell(25, 8, "User", 1, 0, 'C', 1)
    pdf.cell(20, 8, "Date", 1, 0, 'C', 1)
    pdf.cell(20, 8, "Time", 1, 0, 'C', 1)
    pdf.cell(15, 8, "Result", 1, 0, 'C', 1)
    pdf.cell(15, 8, "Conf.", 1, 0, 'C', 1)
    pdf.cell(15, 8, "Feedback", 1, 0, 'C', 1)
    pdf.cell(80, 8, "Job Snippet", 1, 1, 'C', 1)

    pdf.set_font("Arial", size=7)
    for h in history:
        snippet = clean(h.job_description.replace('\n', ' ')[:50] + "...")
        time_str = h.timestamp.strftime('%I:%M %p')
        conf_str = f"{h.confidence:.1f}%"
        feedback = h.feedback if h.feedback else "-"

        pdf.cell(25, 8, clean(h.user.username), 1)
        pdf.cell(20, 8, h.timestamp.strftime('%Y-%m-%d'), 1)
        pdf.cell(20, 8, time_str, 1)
        pdf.cell(15, 8, clean(h.prediction), 1)
        pdf.cell(15, 8, conf_str, 1)
        pdf.cell(15, 8, feedback, 1)
        pdf.cell(80, 8, snippet, 1, 1)

    response = make_response(pdf.output(dest='S').encode('latin-1'))
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = f'attachment; filename=JobCheck_Report_{datetime.now().strftime("%Y%m%d")}.pdf'
    return response

@app.route('/api/token', methods=['POST'])
def create_token():
    """
    New Endpoint: Allows external apps/scripts to login and get a JWT.
    Input: JSON { "username": "...", "password": "..." }
    """
    if not request.is_json:
        return jsonify({"msg": "Missing JSON in request"}), 400

    username = request.json.get("username", None)
    password = request.json.get("password", None)
    
    # Verify User
    user = User.query.filter_by(username=username).first()
    if user and user.password == password:
        # Create Token
        access_token = create_access_token(identity=user.id)
        return jsonify(access_token=access_token)
    
    return jsonify({"msg": "Bad username or password"}), 401

@app.route('/api/predict', methods=['POST'])
@jwt_required()
def api_predict():
    """
    New Endpoint: Protected by JWT. 
    Allows prediction via API (Postman/Mobile App) without using the HTML form.
    """
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.json
    # Expects 'text' key with the full concatenated job description
    input_text = data.get('text', '') 
    
    if not input_text:
        return jsonify({"error": "No text provided"}), 400

    # Prediction Logic
    prediction_prob = model.predict_proba([input_text])[0]
    prob_fake = prediction_prob[1]
    is_fake = prob_fake > 0.5
    
    return jsonify({
        "prediction": "Fake" if is_fake else "Real",
        "confidence": float(max(prediction_prob) * 100),
        "is_fraud": bool(is_fake)
    })

# --- [NEW ROUTES FOR FLAGGING] ---

@app.route('/flag_job', methods=['POST'])
@login_required
def flag_job():
    description = request.form.get('job_description')
    prediction = request.form.get('prediction')
    
    # Create new flagged entry
    new_flag = FlaggedPost(
        user_id=current_user.id,
        job_description=description,
        prediction=prediction,
        job_title="Unknown Title (Extracted)", # Placeholder since we only have raw text input
        company_profile="Unknown Company"      # Placeholder
    )
    
    db.session.add(new_flag)
    db.session.commit()
    flash('Job posting has been flagged successfully!', 'success')
    return redirect(url_for('view_flags'))

@app.route('/flagged_posts')
@login_required
def view_flags():
    # Fetch all flags (ordered by newest first)
    flags = FlaggedPost.query.order_by(FlaggedPost.timestamp.desc()).all()
    return render_template('flags.html', flags=flags)

# [NEW] Route to Remove a Flagged Post (Admin Only)
@app.route('/delete_flag/<int:flag_id>', methods=['POST'])
@login_required
def delete_flag(flag_id):
    if not current_user.is_admin:
        flash('Access Denied', 'error')
        return redirect(url_for('view_flags'))
    
    flag = FlaggedPost.query.get_or_404(flag_id)
    db.session.delete(flag)
    db.session.commit()
    flash('Flagged post removed.', 'success')
    return redirect(url_for('view_flags'))

@app.route('/retrain', methods=['POST'])
@login_required
def retrain_model():
    if not current_user.is_admin:
        flash('Access Denied.')
        return redirect(url_for('dashboard'))
    
    try:
        # 1. Run the training logic
        accuracy = train()
        
        # 2. Reload the model in the running app
        global model
        model = joblib.load(MODEL_PATH)
        
        # 3. Success Message
        flash(f'Training Completed Successfully! New Accuracy: {accuracy*100:.2f}%')
        
    except Exception as e:
        flash(f'Training Failed: {str(e)}')

    return redirect(url_for('admin_panel'))

@app.route('/submit_feedback', methods=['POST'])
@login_required
def submit_feedback():
    p_id = request.form.get('prediction_id')
    feedback_val = request.form.get('feedback')
    
    entry = PredictionHistory.query.get(p_id)
    if entry:
        entry.feedback = feedback_val
        db.session.commit()
        flash('Thanks for your feedback!', 'success')
        
    return redirect(url_for('dashboard'))

@app.route('/delete_history/<int:history_id>', methods=['POST'])
@login_required
def delete_history(history_id):
    if not current_user.is_admin:
        flash('Access Denied.')
        return redirect(url_for('dashboard'))
        
    entry = PredictionHistory.query.get_or_404(history_id)
    db.session.delete(entry)
    db.session.commit()
    flash('History entry removed.', 'success')
    return redirect(url_for('admin_panel'))

if __name__ == '__main__':
    with app.app_context():
        db.create_all() 
    app.run(debug=True)