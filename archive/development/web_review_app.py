"""
Flask-based Web Interface for Router Matching Manual Review

This application provides a web-based interface for domain experts to review
and annotate router matching results. It includes prioritized queues, 
side-by-side comparisons, and comprehensive annotation capabilities.

Features:
- RESTful API for annotation management
- Multiple prioritization strategies
- Real-time progress tracking
- Multi-user support with session management
- Export capabilities in multiple formats
"""

import os
import json
import sqlite3
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_cors import CORS
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

# Import router utilities
try:
    from router_utils import *
except ImportError:
    print("Warning: router_utils not available. Some features may be limited.")

app = Flask(__name__)
app.secret_key = 'router-review-secret-key-change-in-production'
CORS(app)

# Configuration
DATA_DIR = Path("analysis_data")
DB_PATH = "review_system.db"
ANNOTATIONS_DIR = Path("annotations")
ANNOTATIONS_DIR.mkdir(exist_ok=True)


class DatabaseManager:
    """Manages SQLite database operations for the review system."""
    
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Wiki entries table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS wiki_entries (
                    id INTEGER PRIMARY KEY,
                    wiki_index INTEGER UNIQUE,
                    brand_norm TEXT,
                    device_norm TEXT,
                    year INTEGER,
                    known_fcc_id TEXT,
                    dataset_name TEXT,
                    bm25_candidate_count INTEGER,
                    ensemble_top_fcc TEXT,
                    ensemble_top_score REAL,
                    ensemble_gt_rank INTEGER,
                    hybrid_top_fcc TEXT,
                    hybrid_top_score REAL,
                    hybrid_gt_rank INTEGER,
                    faiss_top_fcc TEXT,
                    faiss_top_score REAL,
                    faiss_gt_rank INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Candidates table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS candidates (
                    id INTEGER PRIMARY KEY,
                    wiki_index INTEGER,
                    method TEXT,
                    rank INTEGER,
                    es_id TEXT,
                    score REAL,
                    fcc_norm TEXT,
                    prod_norm TEXT,
                    firm_norm TEXT,
                    year INTEGER,
                    is_ground_truth BOOLEAN,
                    brand_sim REAL,
                    device_sim REAL,
                    semantic_sim REAL,
                    bm25_score REAL,
                    FOREIGN KEY (wiki_index) REFERENCES wiki_entries (wiki_index)
                )
            """)
            
            # Annotations table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS annotations (
                    id INTEGER PRIMARY KEY,
                    wiki_index INTEGER,
                    reviewer_id TEXT,
                    match_quality TEXT,
                    confidence TEXT,
                    notes TEXT,
                    correct_fcc_id TEXT,
                    review_time_seconds REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (wiki_index) REFERENCES wiki_entries (wiki_index)
                )
            """)
            
            # User sessions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS review_sessions (
                    id INTEGER PRIMARY KEY,
                    user_id TEXT,
                    strategy TEXT,
                    current_index INTEGER DEFAULT 0,
                    queue_data TEXT,
                    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_activity TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    items_reviewed INTEGER DEFAULT 0
                )
            """)
            
            # Users table (simple authentication)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    username TEXT UNIQUE,
                    password_hash TEXT,
                    full_name TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.commit()
    
    def load_data_from_csv(self):
        """Load data from CSV files into database."""
        if not DATA_DIR.exists():
            print(f"Data directory {DATA_DIR} not found")
            return
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Load ground truth data
            gt_file = DATA_DIR / "ground_truth_validation.csv"
            if gt_file.exists():
                gt_df = pd.read_csv(gt_file)
                for _, row in gt_df.iterrows():
                    cursor.execute("""
                        INSERT OR REPLACE INTO wiki_entries (
                            wiki_index, brand_norm, device_norm, year, known_fcc_id,
                            dataset_name, bm25_candidate_count, ensemble_top_fcc,
                            ensemble_top_score, ensemble_gt_rank, hybrid_top_fcc,
                            hybrid_top_score, hybrid_gt_rank, faiss_top_fcc,
                            faiss_top_score, faiss_gt_rank
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row['wiki_index'], row['brand_norm'], row['device_norm'],
                        row.get('year'), row.get('known_fcc_id'), 'ground_truth',
                        row.get('bm25_candidate_count'), row.get('ensemble_top_fcc'),
                        row.get('ensemble_top_score'), row.get('ensemble_gt_rank'),
                        row.get('hybrid_top_fcc'), row.get('hybrid_top_score'),
                        row.get('hybrid_gt_rank'), row.get('faiss_top_fcc'),
                        row.get('faiss_top_score'), row.get('faiss_gt_rank')
                    ))
            
            # Load stratified sample data
            strat_file = DATA_DIR / "stratified_sample.csv"
            if strat_file.exists():
                strat_df = pd.read_csv(strat_file)
                for _, row in strat_df.iterrows():
                    cursor.execute("""
                        INSERT OR IGNORE INTO wiki_entries (
                            wiki_index, brand_norm, device_norm, year, known_fcc_id,
                            dataset_name, bm25_candidate_count, ensemble_top_fcc,
                            ensemble_top_score, ensemble_gt_rank, hybrid_top_fcc,
                            hybrid_top_score, hybrid_gt_rank, faiss_top_fcc,
                            faiss_top_score, faiss_gt_rank
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        row['wiki_index'], row['brand_norm'], row['device_norm'],
                        row.get('year'), row.get('known_fcc_id'), 'stratified',
                        row.get('bm25_candidate_count'), row.get('ensemble_top_fcc'),
                        row.get('ensemble_top_score'), row.get('ensemble_gt_rank'),
                        row.get('hybrid_top_fcc'), row.get('hybrid_top_score'),
                        row.get('hybrid_gt_rank'), row.get('faiss_top_fcc'),
                        row.get('faiss_top_score'), row.get('faiss_gt_rank')
                    ))
            
            # Load detailed candidates
            detailed_dir = DATA_DIR / "detailed_candidates"
            for filename in ["ground_truth_detailed.csv", "stratified_detailed.csv", "disagreements_detailed.csv"]:
                file_path = detailed_dir / filename
                if file_path.exists():
                    detailed_df = pd.read_csv(file_path)
                    for _, row in detailed_df.iterrows():
                        cursor.execute("""
                            INSERT OR IGNORE INTO candidates (
                                wiki_index, method, rank, es_id, score, fcc_norm,
                                prod_norm, firm_norm, year, is_ground_truth,
                                brand_sim, device_sim, semantic_sim, bm25_score
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            row['wiki_index'], row['method'], row['rank'],
                            row.get('es_id'), row.get('score'), row.get('fcc_norm'),
                            row.get('prod_norm'), row.get('firm_norm'), row.get('year'),
                            row.get('is_ground_truth', False), row.get('brand_sim'),
                            row.get('device_sim'), row.get('semantic_sim'), row.get('bm25_score')
                        ))
            
            conn.commit()
            print("Database loaded with CSV data")


class ReviewQueueService:
    """Service for managing prioritized review queues."""
    
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
    
    def get_prioritized_queue(self, strategy: str, user_id: str, max_items: int = 500) -> List[Dict]:
        """Generate prioritized review queue based on strategy."""
        with sqlite3.connect(self.db.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Get already annotated items for this user
            cursor.execute("""
                SELECT DISTINCT wiki_index FROM annotations WHERE reviewer_id = ?
            """, (user_id,))
            annotated_indices = [row[0] for row in cursor.fetchall()]
            
            if strategy == 'high_disagreement':
                # Load disagreements from CSV (not in main tables)
                disagreements_file = DATA_DIR / "method_disagreements.csv"
                if disagreements_file.exists():
                    disagreements_df = pd.read_csv(disagreements_file)
                    queue_indices = disagreements_df['wiki_index'].tolist()
                else:
                    queue_indices = []
                    
            elif strategy == 'low_confidence':
                cursor.execute("""
                    SELECT wiki_index FROM wiki_entries 
                    WHERE ensemble_top_score < 0.5 
                    ORDER BY ensemble_top_score ASC
                    LIMIT ?
                """, (max_items,))
                queue_indices = [row[0] for row in cursor.fetchall()]
                
            elif strategy == 'ground_truth_failures':
                cursor.execute("""
                    SELECT wiki_index FROM wiki_entries 
                    WHERE ensemble_gt_rank > 5 OR ensemble_gt_rank = -1
                    ORDER BY ensemble_gt_rank DESC
                    LIMIT ?
                """, (max_items,))
                queue_indices = [row[0] for row in cursor.fetchall()]
                
            elif strategy == 'brand_mismatches':
                # Placeholder - would need additional analysis
                cursor.execute("""
                    SELECT wiki_index FROM wiki_entries 
                    WHERE dataset_name = 'stratified'
                    ORDER BY RANDOM()
                    LIMIT ?
                """, (max_items,))
                queue_indices = [row[0] for row in cursor.fetchall()]
                
            else:  # random_sample
                cursor.execute("""
                    SELECT wiki_index FROM wiki_entries 
                    ORDER BY RANDOM()
                    LIMIT ?
                """, (max_items,))
                queue_indices = [row[0] for row in cursor.fetchall()]
            
            # Filter out already annotated items
            queue_indices = [idx for idx in queue_indices if idx not in annotated_indices]
            
            # Get full details for queue items
            queue_items = []
            for wiki_index in queue_indices[:max_items]:
                cursor.execute("""
                    SELECT * FROM wiki_entries WHERE wiki_index = ?
                """, (wiki_index,))
                row = cursor.fetchone()
                if row:
                    queue_items.append(dict(row))
            
            return queue_items
    
    def get_next_item(self, user_id: str) -> Optional[Dict]:
        """Get next item for user's current session."""
        with sqlite3.connect(self.db.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            # Get current session
            cursor.execute("""
                SELECT * FROM review_sessions 
                WHERE user_id = ? 
                ORDER BY last_activity DESC 
                LIMIT 1
            """, (user_id,))
            session_data = cursor.fetchone()
            
            if not session_data or not session_data['queue_data']:
                return None
            
            queue_indices = json.loads(session_data['queue_data'])
            current_index = session_data['current_index']
            
            if current_index < len(queue_indices):
                wiki_index = queue_indices[current_index]
                cursor.execute("""
                    SELECT * FROM wiki_entries WHERE wiki_index = ?
                """, (wiki_index,))
                return dict(cursor.fetchone()) if cursor.fetchone() else None
            
            return None


class AnnotationService:
    """Service for managing annotations."""
    
    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager
    
    def save_annotation(self, annotation_data: Dict) -> bool:
        """Save or update an annotation."""
        try:
            with sqlite3.connect(self.db.db_path) as conn:
                cursor = conn.cursor()
                
                # Check if annotation exists
                cursor.execute("""
                    SELECT id FROM annotations 
                    WHERE wiki_index = ? AND reviewer_id = ?
                """, (annotation_data['wiki_index'], annotation_data['reviewer_id']))
                
                existing = cursor.fetchone()
                
                if existing:
                    # Update existing annotation
                    cursor.execute("""
                        UPDATE annotations SET
                            match_quality = ?, confidence = ?, notes = ?,
                            correct_fcc_id = ?, review_time_seconds = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                    """, (
                        annotation_data['match_quality'],
                        annotation_data['confidence'],
                        annotation_data['notes'],
                        annotation_data.get('correct_fcc_id', ''),
                        annotation_data.get('review_time_seconds', 0),
                        existing[0]
                    ))
                else:
                    # Create new annotation
                    cursor.execute("""
                        INSERT INTO annotations (
                            wiki_index, reviewer_id, match_quality, confidence,
                            notes, correct_fcc_id, review_time_seconds
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (
                        annotation_data['wiki_index'],
                        annotation_data['reviewer_id'],
                        annotation_data['match_quality'],
                        annotation_data['confidence'],
                        annotation_data['notes'],
                        annotation_data.get('correct_fcc_id', ''),
                        annotation_data.get('review_time_seconds', 0)
                    ))
                
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error saving annotation: {e}")
            return False
    
    def get_annotation(self, wiki_index: int, reviewer_id: str) -> Optional[Dict]:
        """Get existing annotation for a wiki entry and reviewer."""
        with sqlite3.connect(self.db.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM annotations 
                WHERE wiki_index = ? AND reviewer_id = ?
            """, (wiki_index, reviewer_id))
            
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def get_user_stats(self, reviewer_id: str) -> Dict:
        """Get statistics for a specific reviewer."""
        with sqlite3.connect(self.db.db_path) as conn:
            cursor = conn.cursor()
            
            # Basic counts
            cursor.execute("""
                SELECT COUNT(*) as total_annotations,
                       COUNT(DISTINCT wiki_index) as unique_entries
                FROM annotations WHERE reviewer_id = ?
            """, (reviewer_id,))
            counts = cursor.fetchone()
            
            # Quality distribution
            cursor.execute("""
                SELECT match_quality, COUNT(*) as count
                FROM annotations WHERE reviewer_id = ?
                GROUP BY match_quality
            """, (reviewer_id,))
            quality_dist = {row[0]: row[1] for row in cursor.fetchall()}
            
            # Average review time
            cursor.execute("""
                SELECT AVG(review_time_seconds) as avg_time
                FROM annotations 
                WHERE reviewer_id = ? AND review_time_seconds > 0
            """, (reviewer_id,))
            avg_time = cursor.fetchone()[0] or 0
            
            return {
                'total_annotations': counts[0],
                'unique_entries': counts[1],
                'quality_distribution': quality_dist,
                'average_review_time': avg_time
            }


# Initialize services
db_manager = DatabaseManager()
queue_service = ReviewQueueService(db_manager)
annotation_service = AnnotationService(db_manager)

# Load initial data
try:
    db_manager.load_data_from_csv()
except Exception as e:
    print(f"Warning: Could not load CSV data: {e}")


@app.route('/')
def index():
    """Main dashboard page."""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('dashboard.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    """User login page."""
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # Simple authentication (enhance for production)
        if username and password:
            session['user_id'] = username
            session['full_name'] = username.title()
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid credentials')
    
    return render_template('login.html')


@app.route('/logout')
def logout():
    """User logout."""
    session.clear()
    return redirect(url_for('login'))


@app.route('/review')
def review_interface():
    """Main review interface page."""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    return render_template('review.html')


# API Routes

@app.route('/api/queue/<strategy>')
def get_queue(strategy):
    """Get prioritized review queue."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    max_items = request.args.get('max_items', 100, type=int)
    user_id = session['user_id']
    
    try:
        queue_items = queue_service.get_prioritized_queue(strategy, user_id, max_items)
        
        # Save queue to session
        with sqlite3.connect(db_manager.db_path) as conn:
            cursor = conn.cursor()
            
            queue_indices = [item['wiki_index'] for item in queue_items]
            
            # Update or create session
            cursor.execute("""
                INSERT OR REPLACE INTO review_sessions (
                    user_id, strategy, current_index, queue_data, 
                    started_at, last_activity
                ) VALUES (?, ?, 0, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            """, (user_id, strategy, json.dumps(queue_indices)))
            
            conn.commit()
        
        return jsonify({
            'strategy': strategy,
            'total_items': len(queue_items),
            'queue': queue_items
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/queue/next')
def get_next_item():
    """Get next item in current queue."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    user_id = session['user_id']
    
    try:
        item = queue_service.get_next_item(user_id)
        if item:
            return jsonify(item)
        else:
            return jsonify({'message': 'No more items in queue'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/wiki/<int:wiki_index>/candidates')
def get_candidates(wiki_index):
    """Get candidates for a wiki entry."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        with sqlite3.connect(db_manager.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM candidates 
                WHERE wiki_index = ? 
                ORDER BY method, rank
            """, (wiki_index,))
            
            candidates = [dict(row) for row in cursor.fetchall()]
            
            # Group by method
            grouped = {'ensemble': [], 'hybrid': [], 'faiss': []}
            for candidate in candidates:
                method = candidate['method']
                if method in grouped:
                    grouped[method].append(candidate)
            
            return jsonify(grouped)
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/annotations', methods=['POST'])
def save_annotation():
    """Save annotation."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    data = request.json
    data['reviewer_id'] = session['user_id']
    
    try:
        success = annotation_service.save_annotation(data)
        if success:
            # Update session progress
            with sqlite3.connect(db_manager.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE review_sessions 
                    SET current_index = current_index + 1,
                        items_reviewed = items_reviewed + 1,
                        last_activity = CURRENT_TIMESTAMP
                    WHERE user_id = ?
                """, (session['user_id'],))
                conn.commit()
            
            return jsonify({'success': True})
        else:
            return jsonify({'error': 'Failed to save annotation'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/annotations/<int:wiki_index>')
def get_annotation(wiki_index):
    """Get existing annotation."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    annotation = annotation_service.get_annotation(wiki_index, session['user_id'])
    return jsonify(annotation) if annotation else jsonify({})


@app.route('/api/stats/user')
def get_user_stats():
    """Get user statistics."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    stats = annotation_service.get_user_stats(session['user_id'])
    return jsonify(stats)


@app.route('/api/progress')
def get_progress():
    """Get current session progress."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        with sqlite3.connect(db_manager.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM review_sessions 
                WHERE user_id = ? 
                ORDER BY last_activity DESC 
                LIMIT 1
            """, (session['user_id'],))
            
            session_data = cursor.fetchone()
            if session_data:
                queue_data = json.loads(session_data['queue_data']) if session_data['queue_data'] else []
                return jsonify({
                    'current_index': session_data['current_index'],
                    'total_items': len(queue_data),
                    'items_reviewed': session_data['items_reviewed'],
                    'strategy': session_data['strategy']
                })
            else:
                return jsonify({
                    'current_index': 0,
                    'total_items': 0,
                    'items_reviewed': 0,
                    'strategy': 'none'
                })
                
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/export/annotations')
def export_annotations():
    """Export annotations to CSV."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        with sqlite3.connect(db_manager.db_path) as conn:
            df = pd.read_sql_query("""
                SELECT a.*, w.brand_norm, w.device_norm, w.year, w.known_fcc_id
                FROM annotations a
                JOIN wiki_entries w ON a.wiki_index = w.wiki_index
                WHERE a.reviewer_id = ?
                ORDER BY a.created_at DESC
            """, conn, params=(session['user_id'],))
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"annotations_{session['user_id']}_{timestamp}.csv"
        filepath = ANNOTATIONS_DIR / filename
        
        df.to_csv(filepath, index=False)
        
        return jsonify({
            'success': True,
            'filename': filename,
            'path': str(filepath),
            'total_annotations': len(df)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)