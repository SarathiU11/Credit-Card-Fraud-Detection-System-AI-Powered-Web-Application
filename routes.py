import os
import json
from datetime import datetime
from flask import render_template, request, redirect, url_for, flash, jsonify, session, current_app
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
from sqlalchemy import func, desc
import pandas as pd

from app import app, db
from models import User, Transaction, UploadedFile, ModelMetrics
from ml_model import FraudDetectionModel
from utils import allowed_file, process_csv_file, role_required

# Initialize ML model
fraud_model = FraudDetectionModel()

# Authentication routes
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        role = request.form.get('role', 'user')
        
        # Validate input
        if not username or not email or not password:
            flash('All fields are required.', 'error')
            return render_template('register.html')
        
        # Check if user exists
        if User.query.filter_by(username=username).first():
            flash('Username already exists.', 'error')
            return render_template('register.html')
        
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'error')
            return render_template('register.html')
        
        # Create new user
        user = User(username=username, email=email, role=role)
        user.set_password(password)
        
        try:
            db.session.add(user)
            db.session.commit()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        except Exception as e:
            db.session.rollback()
            flash('Registration failed. Please try again.', 'error')
            current_app.logger.error(f"Registration error: {e}")
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            next_page = request.args.get('next')
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect(next_page or url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

# Main routes
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return render_template('index.html')

@app.route('/dashboard')
@login_required
def dashboard():
    # Get user statistics
    total_transactions = Transaction.query.filter_by(user_id=current_user.id).count()
    fraud_transactions = Transaction.query.filter_by(user_id=current_user.id, is_fraud=True).count()
    recent_transactions = Transaction.query.filter_by(user_id=current_user.id).order_by(desc(Transaction.created_at)).limit(5).all()
    
    # Get system statistics for admin/analyst
    system_stats = {}
    if current_user.role in ['admin', 'analyst']:
        system_stats = {
            'total_users': User.query.count(),
            'total_transactions': Transaction.query.count(),
            'total_fraud': Transaction.query.filter_by(is_fraud=True).count(),
            'recent_uploads': UploadedFile.query.order_by(desc(UploadedFile.created_at)).limit(5).all()
        }
    
    return render_template('dashboard.html', 
                         total_transactions=total_transactions,
                         fraud_transactions=fraud_transactions,
                         recent_transactions=recent_transactions,
                         system_stats=system_stats)

# Role-based panel routes
@app.route('/admin')
@login_required
@role_required('admin')
def admin_panel():
    users = User.query.all()
    model_metrics = ModelMetrics.query.order_by(desc(ModelMetrics.training_date)).all()
    system_stats = {
        'total_users': User.query.count(),
        'total_transactions': Transaction.query.count(),
        'total_fraud': Transaction.query.filter_by(is_fraud=True).count(),
        'active_model': ModelMetrics.query.filter_by(is_active=True).first(),
        'fraud_rate': Transaction.query.filter_by(is_fraud=True).count() / max(Transaction.query.count(), 1) * 100
    }
    return render_template('admin_panel.html', users=users, model_metrics=model_metrics, system_stats=system_stats)

@app.route('/analyst')
@login_required
@role_required('analyst')
def analyst_panel():
    # Get analysis data
    fraud_by_day = db.session.query(
        func.date(Transaction.created_at).label('date'),
        func.count(Transaction.id).label('total'),
        func.count(Transaction.id).filter(Transaction.is_fraud == True).label('fraud')
    ).group_by(func.date(Transaction.created_at)).order_by(desc('date')).limit(30).all()
    
    # Get fraud distribution by amount ranges
    amount_ranges = [
        (0, 100), (100, 500), (500, 1000), (1000, 5000), (5000, float('inf'))
    ]
    fraud_by_amount = []
    for min_amt, max_amt in amount_ranges:
        if max_amt == float('inf'):
            query = Transaction.query.filter(Transaction.amount >= min_amt)
            label = f'${min_amt}+'
        else:
            query = Transaction.query.filter(Transaction.amount >= min_amt, Transaction.amount < max_amt)
            label = f'${min_amt}-${max_amt}'
        
        total = query.count()
        fraud = query.filter_by(is_fraud=True).count()
        fraud_by_amount.append({
            'range': label,
            'total': total,
            'fraud': fraud,
            'rate': (fraud / max(total, 1)) * 100
        })
    
    return render_template('analyst_panel.html', 
                         fraud_by_day=fraud_by_day,
                         fraud_by_amount=fraud_by_amount)

@app.route('/user')
@login_required
@role_required('user')
def user_panel():
    user_transactions = Transaction.query.filter_by(user_id=current_user.id).order_by(desc(Transaction.created_at)).all()
    user_files = UploadedFile.query.filter_by(user_id=current_user.id).order_by(desc(UploadedFile.created_at)).all()
    
    return render_template('user_panel.html', 
                         transactions=user_transactions,
                         uploaded_files=user_files)

# File upload routes
@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected.', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        if file.filename == '':
            flash('No file selected.', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
            filename = timestamp + filename
            filepath = os.path.join(current_app.config['UPLOAD_FOLDER'], filename)
            
            try:
                file.save(filepath)
                
                # Create upload record
                upload_record = UploadedFile(
                    user_id=current_user.id,
                    filename=filename,
                    original_filename=file.filename,
                    file_size=os.path.getsize(filepath)
                )
                db.session.add(upload_record)
                db.session.commit()
                
                # Process the file
                result = process_csv_file(filepath, upload_record.id, fraud_model)
                
                if result['success']:
                    flash(f'File uploaded and processed successfully! {result["records_processed"]} records processed, {result["fraud_detected"]} fraud cases detected.', 'success')
                else:
                    flash(f'File upload failed: {result["error"]}', 'error')
                
                return redirect(url_for('dashboard'))
            
            except Exception as e:
                current_app.logger.error(f"File upload error: {e}")
                flash('File upload failed. Please try again.', 'error')
        else:
            flash('Invalid file type. Please upload a CSV file.', 'error')
    
    return render_template('upload.html')

# Real-time fraud detection
@app.route('/real-time', methods=['GET', 'POST'])
@login_required
def real_time_detection():
    if request.method == 'POST':
        try:
            # Get form data
            amount = float(request.form['amount'])
            time_val = float(request.form.get('time', 0))
            
            # Get V1-V28 features (optional, can be 0 if not provided)
            features = [time_val, amount]
            for i in range(1, 29):
                v_val = request.form.get(f'v{i}', 0)
                features.append(float(v_val) if v_val else 0.0)
            
            # Make prediction
            prediction_result = fraud_model.predict_single(features)
            
            # Save transaction
            transaction = Transaction(
                user_id=current_user.id,
                amount=amount,
                time=time_val,
                fraud_probability=prediction_result['probability'],
                is_fraud=prediction_result['is_fraud'],
                model_version=fraud_model.model_version,
                processed_at=datetime.utcnow()
            )
            
            # Set V features
            for i in range(1, 29):
                v_val = request.form.get(f'v{i}', 0)
                setattr(transaction, f'v{i}', float(v_val) if v_val else 0.0)
            
            db.session.add(transaction)
            db.session.commit()
            
            # Return result
            result = {
                'success': True,
                'probability': prediction_result['probability'],
                'is_fraud': prediction_result['is_fraud'],
                'confidence': prediction_result['confidence'],
                'transaction_id': transaction.id
            }
            
            flash(f'Transaction processed! Fraud probability: {prediction_result["probability"]:.2%}', 
                  'warning' if prediction_result['is_fraud'] else 'success')
            
        except Exception as e:
            current_app.logger.error(f"Real-time detection error: {e}")
            flash('Error processing transaction. Please check your input.', 'error')
            result = {'success': False, 'error': str(e)}
    
    return render_template('real_time.html')

# API endpoints for charts and real-time updates
@app.route('/api/fraud-stats')
@login_required
def fraud_stats_api():
    """API endpoint for fraud statistics - used by charts"""
    try:
        # Get daily fraud stats for the last 30 days
        daily_stats = db.session.query(
            func.date(Transaction.created_at).label('date'),
            func.count(Transaction.id).label('total'),
            func.sum(func.cast(Transaction.is_fraud, db.Integer)).label('fraud')
        ).filter(
            Transaction.created_at >= datetime.now().replace(hour=0, minute=0, second=0) - pd.Timedelta(days=30)
        ).group_by(func.date(Transaction.created_at)).all()
        
        data = {
            'dates': [stat.date.strftime('%Y-%m-%d') for stat in daily_stats],
            'total': [stat.total for stat in daily_stats],
            'fraud': [stat.fraud or 0 for stat in daily_stats]
        }
        
        return jsonify(data)
    except Exception as e:
        current_app.logger.error(f"Fraud stats API error: {e}")
        return jsonify({'error': 'Failed to fetch fraud statistics'}), 500

@app.route('/api/predict', methods=['POST'])
@login_required
def predict_api():
    """API endpoint for real-time fraud prediction"""
    try:
        data = request.get_json()
        features = data.get('features', [])
        
        if len(features) != 30:  # Time, Amount, V1-V28
            return jsonify({'error': 'Invalid feature array length'}), 400
        
        prediction_result = fraud_model.predict_single(features)
        return jsonify(prediction_result)
    
    except Exception as e:
        current_app.logger.error(f"Prediction API error: {e}")
        return jsonify({'error': 'Prediction failed'}), 500

# Error handlers
@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404

@app.errorhandler(403)
def forbidden_error(error):
    return render_template('403.html'), 403

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return render_template('500.html'), 500
