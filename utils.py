import os
import logging
import pandas as pd
from datetime import datetime
from functools import wraps
from flask import flash, redirect, url_for, current_app
from flask_login import current_user
from app import db
from models import Transaction, UploadedFile

# File upload utilities
ALLOWED_EXTENSIONS = {'csv'}

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_csv_file(filepath, upload_id, fraud_model):
    """
    Process uploaded CSV file and run fraud detection
    
    Args:
        filepath (str): Path to the uploaded CSV file
        upload_id (int): ID of the UploadedFile record
        fraud_model: Instance of FraudDetectionModel
        
    Returns:
        dict: Processing results
    """
    try:
        # Get upload record
        upload_record = UploadedFile.query.get(upload_id)
        if not upload_record:
            return {'success': False, 'error': 'Upload record not found'}
        
        # Update status
        upload_record.processing_status = 'processing'
        db.session.commit()
        
        # Read CSV file
        try:
            df = pd.read_csv(filepath)
        except Exception as e:
            error_msg = f"Error reading CSV file: {str(e)}"
            upload_record.processing_status = 'error'
            upload_record.error_message = error_msg
            db.session.commit()
            return {'success': False, 'error': error_msg}
        
        # Validate required columns
        required_columns = ['Time', 'Amount']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            error_msg = f"Missing required columns: {', '.join(missing_columns)}"
            upload_record.processing_status = 'error'
            upload_record.error_message = error_msg
            db.session.commit()
            return {'success': False, 'error': error_msg}
        
        # Process data with fraud detection
        df_with_predictions = fraud_model.predict_batch(df)
        
        # Save transactions to database
        records_processed = 0
        fraud_detected = 0
        
        for _, row in df_with_predictions.iterrows():
            try:
                transaction = Transaction(
                    user_id=upload_record.user_id,
                    amount=float(row['Amount']),
                    time=float(row['Time']),
                    fraud_probability=float(row.get('fraud_probability', 0)),
                    is_fraud=bool(row.get('is_fraud', False)),
                    model_version=row.get('model_version', 'unknown'),
                    processed_at=datetime.utcnow()
                )
                
                # Add V1-V28 features if present
                for i in range(1, 29):
                    col_name = f'V{i}'
                    if col_name in row:
                        setattr(transaction, f'v{i}', float(row[col_name]))
                
                db.session.add(transaction)
                records_processed += 1
                
                if transaction.is_fraud:
                    fraud_detected += 1
                    
            except Exception as e:
                logging.error(f"Error processing row: {e}")
                continue
        
        # Update upload record
        upload_record.records_processed = records_processed
        upload_record.fraud_detected = fraud_detected
        upload_record.processing_status = 'completed'
        upload_record.processed_at = datetime.utcnow()
        
        db.session.commit()
        
        # Clean up uploaded file
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as e:
            logging.warning(f"Could not remove uploaded file: {e}")
        
        return {
            'success': True,
            'records_processed': records_processed,
            'fraud_detected': fraud_detected
        }
        
    except Exception as e:
        logging.error(f"Error processing CSV file: {e}")
        
        # Update upload record with error
        try:
            upload_record = UploadedFile.query.get(upload_id)
            if upload_record:
                upload_record.processing_status = 'error'
                upload_record.error_message = str(e)
                db.session.commit()
        except:
            pass
        
        return {'success': False, 'error': str(e)}

# Role-based access control
def role_required(required_role):
    """
    Decorator to require specific user role
    
    Args:
        required_role (str): Required role ('admin', 'analyst', 'user')
    """
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not current_user.is_authenticated:
                flash('Please log in to access this page.', 'error')
                return redirect(url_for('login'))
            
            if not current_user.has_role(required_role):
                flash(f'Access denied. {required_role.title()} role required.', 'error')
                return redirect(url_for('dashboard'))
            
            return f(*args, **kwargs)
        return decorated_function
    return decorator

def admin_required(f):
    """Decorator to require admin role"""
    return role_required('admin')(f)

def analyst_required(f):
    """Decorator to require analyst role"""
    return role_required('analyst')(f)

# Data validation utilities
def validate_transaction_data(data):
    """
    Validate transaction data before processing
    
    Args:
        data (dict): Transaction data
        
    Returns:
        tuple: (is_valid, error_message)
    """
    try:
        # Check required fields
        required_fields = ['amount', 'time']
        for field in required_fields:
            if field not in data:
                return False, f"Missing required field: {field}"
        
        # Validate amount
        try:
            amount = float(data['amount'])
            if amount < 0:
                return False, "Amount must be non-negative"
            if amount > 1000000:  # $1M limit
                return False, "Amount exceeds maximum limit"
        except (ValueError, TypeError):
            return False, "Invalid amount value"
        
        # Validate time
        try:
            time_val = float(data['time'])
            if time_val < 0:
                return False, "Time must be non-negative"
        except (ValueError, TypeError):
            return False, "Invalid time value"
        
        # Validate V features if present
        for i in range(1, 29):
            v_field = f'v{i}'
            if v_field in data:
                try:
                    float(data[v_field])
                except (ValueError, TypeError):
                    return False, f"Invalid value for {v_field}"
        
        return True, None
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"

# Utility functions for data formatting
def format_currency(amount):
    """Format amount as currency"""
    return f"${amount:,.2f}"

def format_percentage(value):
    """Format value as percentage"""
    return f"{value:.2%}"

def format_datetime(dt):
    """Format datetime for display"""
    if dt:
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    return 'N/A'

def get_fraud_risk_level(probability):
    """
    Get risk level based on fraud probability
    
    Args:
        probability (float): Fraud probability (0-1)
        
    Returns:
        tuple: (risk_level, css_class)
    """
    if probability >= 0.8:
        return 'High Risk', 'danger'
    elif probability >= 0.5:
        return 'Medium Risk', 'warning'
    elif probability >= 0.2:
        return 'Low Risk', 'info'
    else:
        return 'Very Low Risk', 'success'

# Database utilities
def safe_commit():
    """Safely commit database transaction with rollback on error"""
    try:
        db.session.commit()
        return True
    except Exception as e:
        db.session.rollback()
        logging.error(f"Database commit error: {e}")
        return False

def get_or_create(model, **kwargs):
    """Get existing instance or create new one"""
    instance = model.query.filter_by(**kwargs).first()
    if instance:
        return instance, False
    else:
        instance = model(**kwargs)
        db.session.add(instance)
        return instance, True
