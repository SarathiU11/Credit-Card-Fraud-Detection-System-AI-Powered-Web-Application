from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from app import db

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    role = db.Column(db.String(20), nullable=False, default='user')  # admin, analyst, user
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)
    
    # Relationships
    transactions = db.relationship('Transaction', backref='user_ref', lazy=True)
    uploaded_files = db.relationship('UploadedFile', backref='user_ref', lazy=True)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def has_role(self, role):
        return self.role == role

    def __repr__(self):
        return f'<User {self.username}>'

class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    
    # Transaction features for ML model
    amount = db.Column(db.Float, nullable=False)
    time = db.Column(db.Float, nullable=False)  # Time in seconds from first transaction
    v1 = db.Column(db.Float, nullable=True)   # PCA components V1-V28
    v2 = db.Column(db.Float, nullable=True)
    v3 = db.Column(db.Float, nullable=True)
    v4 = db.Column(db.Float, nullable=True)
    v5 = db.Column(db.Float, nullable=True)
    v6 = db.Column(db.Float, nullable=True)
    v7 = db.Column(db.Float, nullable=True)
    v8 = db.Column(db.Float, nullable=True)
    v9 = db.Column(db.Float, nullable=True)
    v10 = db.Column(db.Float, nullable=True)
    v11 = db.Column(db.Float, nullable=True)
    v12 = db.Column(db.Float, nullable=True)
    v13 = db.Column(db.Float, nullable=True)
    v14 = db.Column(db.Float, nullable=True)
    v15 = db.Column(db.Float, nullable=True)
    v16 = db.Column(db.Float, nullable=True)
    v17 = db.Column(db.Float, nullable=True)
    v18 = db.Column(db.Float, nullable=True)
    v19 = db.Column(db.Float, nullable=True)
    v20 = db.Column(db.Float, nullable=True)
    v21 = db.Column(db.Float, nullable=True)
    v22 = db.Column(db.Float, nullable=True)
    v23 = db.Column(db.Float, nullable=True)
    v24 = db.Column(db.Float, nullable=True)
    v25 = db.Column(db.Float, nullable=True)
    v26 = db.Column(db.Float, nullable=True)
    v27 = db.Column(db.Float, nullable=True)
    v28 = db.Column(db.Float, nullable=True)
    
    # Prediction results
    fraud_probability = db.Column(db.Float, nullable=True)
    is_fraud = db.Column(db.Boolean, nullable=True)
    model_version = db.Column(db.String(50), nullable=True)
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    processed_at = db.Column(db.DateTime, nullable=True)
    
    def to_feature_array(self):
        """Convert transaction to feature array for ML model"""
        features = [
            self.time, self.amount
        ]
        # Add V1-V28 features
        for i in range(1, 29):
            v_value = getattr(self, f'v{i}')
            features.append(v_value if v_value is not None else 0.0)
        return features

    def __repr__(self):
        return f'<Transaction {self.id} - Amount: {self.amount}>'

class UploadedFile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_size = db.Column(db.Integer, nullable=False)
    records_processed = db.Column(db.Integer, default=0)
    fraud_detected = db.Column(db.Integer, default=0)
    processing_status = db.Column(db.String(50), default='pending')  # pending, processing, completed, error
    error_message = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    processed_at = db.Column(db.DateTime, nullable=True)

    def __repr__(self):
        return f'<UploadedFile {self.original_filename}>'

class ModelMetrics(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    model_version = db.Column(db.String(50), nullable=False)
    accuracy = db.Column(db.Float, nullable=True)
    precision = db.Column(db.Float, nullable=True)
    recall = db.Column(db.Float, nullable=True)
    f1_score = db.Column(db.Float, nullable=True)
    auc_score = db.Column(db.Float, nullable=True)
    training_date = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=False)

    def __repr__(self):
        return f'<ModelMetrics {self.model_version}>'
