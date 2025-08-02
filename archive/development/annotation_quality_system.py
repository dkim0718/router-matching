"""
Annotation Quality Assurance System for Router Matching

This module provides comprehensive quality assurance for manual annotations,
including inter-annotator agreement tracking, reviewer performance analytics,
bias detection, and quality control workflows.

Key Features:
- Inter-annotator agreement calculation (Cohen's kappa, Fleiss' kappa)
- Reviewer performance tracking and analytics
- Bias detection in annotation patterns
- Quality control checkpoints and validation
- Annotation confidence and consistency scoring
- Training and calibration workflows for reviewers
- Automated quality alerts and recommendations

Usage:
    from annotation_quality_system import AnnotationQualityManager
    
    qm = AnnotationQualityManager()
    qm.add_annotation(reviewer_id, wiki_index, annotation_data)
    
    # Generate quality report
    report = qm.generate_quality_report()
    
    # Check reviewer agreement
    agreement = qm.calculate_inter_annotator_agreement()
"""

import os
import json
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, asdict
from collections import defaultdict, Counter
import logging
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

# Statistical imports for agreement calculations
try:
    from sklearn.metrics import cohen_kappa_score
    from scipy import stats
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

logger = logging.getLogger(__name__)


class AnnotationType(Enum):
    """Types of annotations in the system."""
    MANUAL_MATCH = "manual_match"
    VALIDATION = "validation"
    DISAGREEMENT_RESOLUTION = "disagreement_resolution"
    GROUND_TRUTH_VERIFICATION = "ground_truth_verification"


class QualityLevel(Enum):
    """Quality assessment levels for annotations."""
    EXCELLENT = "excellent"    # >95% agreement
    GOOD = "good"             # 85-95% agreement
    ACCEPTABLE = "acceptable"  # 75-85% agreement
    NEEDS_IMPROVEMENT = "needs_improvement"  # 65-75% agreement
    POOR = "poor"             # <65% agreement


@dataclass
class AnnotationRecord:
    """Single annotation record."""
    annotation_id: str
    timestamp: datetime
    reviewer_id: str
    wiki_index: int
    annotation_type: AnnotationType
    selected_fcc_id: str
    confidence: float
    rationale: str
    time_spent_seconds: int
    brand_norm: str
    device_norm: str
    candidate_fcc_ids: List[str]
    ground_truth_fcc_id: Optional[str]
    is_correct: Optional[bool]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'annotation_id': self.annotation_id,
            'timestamp': self.timestamp.isoformat(),
            'reviewer_id': self.reviewer_id,
            'wiki_index': self.wiki_index,
            'annotation_type': self.annotation_type.value,
            'selected_fcc_id': self.selected_fcc_id,
            'confidence': self.confidence,
            'rationale': self.rationale,
            'time_spent_seconds': self.time_spent_seconds,
            'brand_norm': self.brand_norm,
            'device_norm': self.device_norm,
            'candidate_fcc_ids': json.dumps(self.candidate_fcc_ids),
            'ground_truth_fcc_id': self.ground_truth_fcc_id,
            'is_correct': self.is_correct,
            'metadata': json.dumps(self.metadata)
        }


@dataclass
class ReviewerMetrics:
    """Performance metrics for individual reviewers."""
    reviewer_id: str
    total_annotations: int
    accuracy: float
    mean_confidence: float
    confidence_calibration: float  # How well confidence predicts accuracy
    mean_time_per_annotation: float
    consistency_score: float  # Agreement with other reviewers
    bias_score: float  # Tendency to favor certain methods/brands
    quality_level: QualityLevel
    annotation_velocity: float  # Annotations per day
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgreementMetrics:
    """Inter-annotator agreement metrics."""
    metric_type: str  # 'pairwise', 'fleiss_kappa', etc.
    score: float
    interpretation: str
    sample_size: int
    reviewers_involved: List[str]
    calculation_timestamp: datetime
    confidence_interval: Optional[Tuple[float, float]]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'metric_type': self.metric_type,
            'score': self.score,
            'interpretation': self.interpretation,
            'sample_size': self.sample_size,
            'reviewers_involved': self.reviewers_involved,
            'calculation_timestamp': self.calculation_timestamp.isoformat(),
            'confidence_interval': self.confidence_interval
        }


class AgreementCalculator:
    """Calculate various inter-annotator agreement metrics."""
    
    @staticmethod
    def calculate_pairwise_agreement(annotations_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate pairwise agreement between all reviewer pairs."""
        if annotations_df.empty:
            return {}
        
        # Group by wiki_index to find items annotated by multiple reviewers
        multi_annotated = annotations_df.groupby('wiki_index').filter(lambda x: len(x) > 1)
        
        if multi_annotated.empty:
            return {}
        
        reviewers = multi_annotated['reviewer_id'].unique()
        pairwise_scores = {}
        
        for i, reviewer1 in enumerate(reviewers):
            for reviewer2 in reviewers[i+1:]:
                # Find items both reviewers annotated
                r1_annotations = multi_annotated[multi_annotated['reviewer_id'] == reviewer1]
                r2_annotations = multi_annotated[multi_annotated['reviewer_id'] == reviewer2]
                
                common_items = set(r1_annotations['wiki_index']) & set(r2_annotations['wiki_index'])
                
                if len(common_items) < 2:
                    continue
                
                # Calculate agreement
                agreements = 0
                total = 0
                
                for wiki_index in common_items:
                    r1_selection = r1_annotations[r1_annotations['wiki_index'] == wiki_index]['selected_fcc_id'].iloc[0]
                    r2_selection = r2_annotations[r2_annotations['wiki_index'] == wiki_index]['selected_fcc_id'].iloc[0]
                    
                    if r1_selection == r2_selection:
                        agreements += 1
                    total += 1
                
                if total > 0:
                    pairwise_scores[f"{reviewer1}-{reviewer2}"] = agreements / total
        
        return pairwise_scores
    
    @staticmethod
    def calculate_cohens_kappa(annotations_df: pd.DataFrame, 
                              reviewer1: str, reviewer2: str) -> Optional[float]:
        """Calculate Cohen's kappa for two specific reviewers."""
        if not HAS_SKLEARN:
            logger.warning("sklearn not available for Cohen's kappa calculation")
            return None
        
        # Find items both reviewers annotated
        r1_annotations = annotations_df[annotations_df['reviewer_id'] == reviewer1]
        r2_annotations = annotations_df[annotations_df['reviewer_id'] == reviewer2]
        
        common_items = set(r1_annotations['wiki_index']) & set(r2_annotations['wiki_index'])
        
        if len(common_items) < 5:  # Need minimum samples
            return None
        
        r1_labels = []
        r2_labels = []
        
        for wiki_index in common_items:
            r1_selection = r1_annotations[r1_annotations['wiki_index'] == wiki_index]['selected_fcc_id'].iloc[0]
            r2_selection = r2_annotations[r2_annotations['wiki_index'] == wiki_index]['selected_fcc_id'].iloc[0]
            
            r1_labels.append(r1_selection)
            r2_labels.append(r2_selection)
        
        try:
            return cohen_kappa_score(r1_labels, r2_labels)
        except Exception as e:
            logger.error(f"Error calculating Cohen's kappa: {e}")
            return None
    
    @staticmethod
    def calculate_fleiss_kappa(annotations_df: pd.DataFrame) -> Optional[float]:
        """Calculate Fleiss' kappa for multiple reviewers."""
        # Group by wiki_index and count annotations per item
        item_annotations = annotations_df.groupby('wiki_index').agg({
            'selected_fcc_id': 'count',
            'reviewer_id': 'nunique'
        }).rename(columns={'selected_fcc_id': 'annotation_count'})
        
        # Filter items with multiple annotations
        multi_annotated = item_annotations[item_annotations['reviewer_id'] >= 2]
        
        if multi_annotated.empty:
            return None
        
        # Implementation of Fleiss' kappa (simplified)
        # This is a basic implementation - for production use, consider using specialized libraries
        
        # Get all unique FCC IDs (categories)
        all_fcc_ids = annotations_df['selected_fcc_id'].unique()
        n_categories = len(all_fcc_ids)
        n_items = len(multi_annotated)
        
        if n_items < 5 or n_categories < 2:
            return None
        
        # Create agreement matrix
        agreement_matrix = np.zeros((n_items, n_categories))
        
        for i, wiki_index in enumerate(multi_annotated.index):
            item_annotations = annotations_df[annotations_df['wiki_index'] == wiki_index]
            n_raters = len(item_annotations)
            
            for j, fcc_id in enumerate(all_fcc_ids):
                count = len(item_annotations[item_annotations['selected_fcc_id'] == fcc_id])
                agreement_matrix[i, j] = count
        
        # Calculate Fleiss' kappa
        try:
            n_raters = multi_annotated['annotation_count'].iloc[0]  # Assuming consistent number of raters
            
            # Calculate observed agreement
            p_i = np.sum(agreement_matrix * (agreement_matrix - 1), axis=1) / (n_raters * (n_raters - 1))
            p_bar = np.mean(p_i)
            
            # Calculate expected agreement
            p_j = np.sum(agreement_matrix, axis=0) / (n_items * n_raters)
            p_e = np.sum(p_j ** 2)
            
            # Fleiss' kappa
            if p_e == 1.0:
                return 1.0
            
            kappa = (p_bar - p_e) / (1 - p_e)
            return kappa
            
        except Exception as e:
            logger.error(f"Error calculating Fleiss' kappa: {e}")
            return None
    
    @staticmethod
    def interpret_kappa_score(kappa: float) -> str:
        """Interpret kappa score according to Landis and Koch scale."""
        if kappa < 0:
            return "Poor (Less than chance agreement)"
        elif kappa < 0.2:
            return "Slight (Poor agreement)"
        elif kappa < 0.4:
            return "Fair (Moderate agreement)"
        elif kappa < 0.6:
            return "Moderate (Good agreement)"
        elif kappa < 0.8:
            return "Substantial (Very good agreement)"
        else:
            return "Almost perfect (Excellent agreement)"


class BiasDetector:
    """Detect annotation biases and patterns."""
    
    @staticmethod
    def detect_method_bias(annotations_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Detect bias towards specific matching methods."""
        if annotations_df.empty:
            return {}
        
        method_bias = {}
        
        for reviewer_id in annotations_df['reviewer_id'].unique():
            reviewer_annotations = annotations_df[annotations_df['reviewer_id'] == reviewer_id]
            
            # If we have method information in metadata
            method_selections = []
            for _, row in reviewer_annotations.iterrows():
                metadata = json.loads(row['metadata']) if row['metadata'] else {}
                preferred_method = metadata.get('preferred_method')
                if preferred_method:
                    method_selections.append(preferred_method)
            
            if method_selections:
                method_counts = Counter(method_selections)
                total = len(method_selections)
                method_probs = {method: count/total for method, count in method_counts.items()}
                
                # Calculate bias score (deviation from uniform distribution)
                uniform_prob = 1.0 / len(method_counts)
                bias_score = sum(abs(prob - uniform_prob) for prob in method_probs.values()) / 2
                
                method_bias[reviewer_id] = {
                    'bias_score': bias_score,
                    'method_preferences': method_probs
                }
        
        return method_bias
    
    @staticmethod
    def detect_brand_bias(annotations_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Detect bias towards specific brands."""
        if annotations_df.empty:
            return {}
        
        brand_bias = {}
        
        # Get brand distribution across all annotations
        overall_brand_dist = annotations_df['brand_norm'].value_counts(normalize=True).to_dict()
        
        for reviewer_id in annotations_df['reviewer_id'].unique():
            reviewer_annotations = annotations_df[annotations_df['reviewer_id'] == reviewer_id]
            
            if len(reviewer_annotations) < 10:  # Need minimum samples
                continue
            
            # Get reviewer's brand distribution
            reviewer_brand_dist = reviewer_annotations['brand_norm'].value_counts(normalize=True).to_dict()
            
            # Calculate KL divergence as bias measure
            bias_score = BiasDetector._calculate_kl_divergence(reviewer_brand_dist, overall_brand_dist)
            
            brand_bias[reviewer_id] = {
                'bias_score': bias_score,
                'brand_distribution': reviewer_brand_dist
            }
        
        return brand_bias
    
    @staticmethod
    def detect_confidence_bias(annotations_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Detect patterns in confidence scoring."""
        if annotations_df.empty:
            return {}
        
        confidence_bias = {}
        
        overall_confidence_stats = {
            'mean': annotations_df['confidence'].mean(),
            'std': annotations_df['confidence'].std()
        }
        
        for reviewer_id in annotations_df['reviewer_id'].unique():
            reviewer_annotations = annotations_df[annotations_df['reviewer_id'] == reviewer_id]
            
            if len(reviewer_annotations) < 10:
                continue
            
            reviewer_confidence_stats = {
                'mean': reviewer_annotations['confidence'].mean(),
                'std': reviewer_annotations['confidence'].std()
            }
            
            # Calculate bias indicators
            mean_bias = abs(reviewer_confidence_stats['mean'] - overall_confidence_stats['mean'])
            std_bias = abs(reviewer_confidence_stats['std'] - overall_confidence_stats['std'])
            
            # Check for overconfidence or underconfidence patterns
            if 'is_correct' in reviewer_annotations.columns:
                correct_annotations = reviewer_annotations[reviewer_annotations['is_correct'] == True]
                incorrect_annotations = reviewer_annotations[reviewer_annotations['is_correct'] == False]
                
                overconfidence = 0
                if not incorrect_annotations.empty:
                    overconfidence = incorrect_annotations['confidence'].mean()
                
                underconfidence = 0
                if not correct_annotations.empty:
                    underconfidence = 1.0 - correct_annotations['confidence'].mean()
            else:
                overconfidence = 0
                underconfidence = 0
            
            confidence_bias[reviewer_id] = {
                'mean_bias': mean_bias,
                'std_bias': std_bias,
                'overconfidence_score': overconfidence,
                'underconfidence_score': underconfidence,
                'confidence_stats': reviewer_confidence_stats
            }
        
        return confidence_bias
    
    @staticmethod
    def _calculate_kl_divergence(p_dist: Dict[str, float], q_dist: Dict[str, float]) -> float:
        """Calculate KL divergence between two probability distributions."""
        kl_div = 0.0
        
        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        
        all_keys = set(p_dist.keys()) | set(q_dist.keys())
        
        for key in all_keys:
            p = p_dist.get(key, epsilon)
            q = q_dist.get(key, epsilon)
            
            if p > epsilon:
                kl_div += p * np.log(p / q)
        
        return kl_div


class AnnotationQualityManager:
    """
    Main class for managing annotation quality assurance.
    
    Provides comprehensive tracking, analysis, and reporting of annotation quality
    including inter-annotator agreement, reviewer performance, and bias detection.
    """
    
    def __init__(self, db_path: str = "annotation_quality.db"):
        """
        Initialize the annotation quality manager.
        
        Args:
            db_path: Path to SQLite database for storing annotation data
        """
        self.db_path = db_path
        self.agreement_calculator = AgreementCalculator()
        self.bias_detector = BiasDetector()
        
        # Initialize database
        self._init_database()
        
        logger.info("AnnotationQualityManager initialized")
    
    def _init_database(self):
        """Initialize SQLite database for annotation storage."""
        conn = sqlite3.connect(self.db_path)
        
        # Create annotations table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS annotations (
                annotation_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                reviewer_id TEXT NOT NULL,
                wiki_index INTEGER NOT NULL,
                annotation_type TEXT NOT NULL,
                selected_fcc_id TEXT NOT NULL,
                confidence REAL NOT NULL,
                rationale TEXT,
                time_spent_seconds INTEGER NOT NULL,
                brand_norm TEXT NOT NULL,
                device_norm TEXT NOT NULL,
                candidate_fcc_ids TEXT,
                ground_truth_fcc_id TEXT,
                is_correct INTEGER,
                metadata TEXT
            )
        ''')
        
        # Create reviewer metrics table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS reviewer_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                reviewer_id TEXT NOT NULL,
                calculation_date TEXT NOT NULL,
                total_annotations INTEGER NOT NULL,
                accuracy REAL NOT NULL,
                mean_confidence REAL NOT NULL,
                confidence_calibration REAL NOT NULL,
                mean_time_per_annotation REAL NOT NULL,
                consistency_score REAL NOT NULL,
                bias_score REAL NOT NULL,
                quality_level TEXT NOT NULL,
                annotation_velocity REAL NOT NULL
            )
        ''')
        
        # Create agreement metrics table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS agreement_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                metric_type TEXT NOT NULL,
                score REAL NOT NULL,
                interpretation TEXT NOT NULL,
                sample_size INTEGER NOT NULL,
                reviewers_involved TEXT NOT NULL,
                calculation_timestamp TEXT NOT NULL,
                confidence_interval TEXT
            )
        ''')
        
        # Create quality control sessions table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS quality_sessions (
                session_id TEXT PRIMARY KEY,
                session_type TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                participants TEXT NOT NULL,
                items_reviewed INTEGER,
                consensus_reached INTEGER,
                session_notes TEXT,
                metadata TEXT
            )
        ''')
        
        # Create indexes
        conn.execute('CREATE INDEX IF NOT EXISTS idx_annotations_reviewer ON annotations(reviewer_id)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_annotations_wiki_index ON annotations(wiki_index)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_annotations_timestamp ON annotations(timestamp)')
        
        conn.commit()
        conn.close()
        
        logger.info("Annotation quality database initialized")
    
    def add_annotation(self, annotation: AnnotationRecord):
        """
        Add a new annotation to the quality tracking system.
        
        Args:
            annotation: AnnotationRecord object containing annotation details
        """
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            annotation_dict = annotation.to_dict()
            
            cursor.execute('''
                INSERT OR REPLACE INTO annotations (
                    annotation_id, timestamp, reviewer_id, wiki_index, annotation_type,
                    selected_fcc_id, confidence, rationale, time_spent_seconds,
                    brand_norm, device_norm, candidate_fcc_ids, ground_truth_fcc_id,
                    is_correct, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                annotation_dict['annotation_id'],
                annotation_dict['timestamp'],
                annotation_dict['reviewer_id'],
                annotation_dict['wiki_index'],
                annotation_dict['annotation_type'],
                annotation_dict['selected_fcc_id'],
                annotation_dict['confidence'],
                annotation_dict['rationale'],
                annotation_dict['time_spent_seconds'],
                annotation_dict['brand_norm'],
                annotation_dict['device_norm'],
                annotation_dict['candidate_fcc_ids'],
                annotation_dict['ground_truth_fcc_id'],
                annotation_dict['is_correct'],
                annotation_dict['metadata']
            ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Added annotation {annotation.annotation_id} from reviewer {annotation.reviewer_id}")
            
        except Exception as e:
            logger.error(f"Error adding annotation: {e}")
    
    def calculate_inter_annotator_agreement(self, days_back: int = 30) -> List[AgreementMetrics]:
        """
        Calculate inter-annotator agreement metrics.
        
        Args:
            days_back: Number of days back to include in calculation
            
        Returns:
            List of AgreementMetrics objects
        """
        try:
            cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            annotations_df = pd.read_sql_query('''
                SELECT * FROM annotations 
                WHERE timestamp > ?
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            conn.close()
            
            if annotations_df.empty:
                return []
            
            agreement_metrics = []
            calculation_time = datetime.now()
            
            # Calculate pairwise agreement
            pairwise_scores = self.agreement_calculator.calculate_pairwise_agreement(annotations_df)
            
            if pairwise_scores:
                overall_pairwise = np.mean(list(pairwise_scores.values()))
                
                agreement_metrics.append(AgreementMetrics(
                    metric_type="pairwise_agreement",
                    score=overall_pairwise,
                    interpretation=f"Average pairwise agreement: {overall_pairwise:.1%}",
                    sample_size=len(annotations_df),
                    reviewers_involved=list(annotations_df['reviewer_id'].unique()),
                    calculation_timestamp=calculation_time,
                    confidence_interval=None
                ))
            
            # Calculate Fleiss' kappa if multiple reviewers
            reviewers = annotations_df['reviewer_id'].unique()
            if len(reviewers) >= 3:
                fleiss_kappa = self.agreement_calculator.calculate_fleiss_kappa(annotations_df)
                
                if fleiss_kappa is not None:
                    agreement_metrics.append(AgreementMetrics(
                        metric_type="fleiss_kappa",
                        score=fleiss_kappa,
                        interpretation=self.agreement_calculator.interpret_kappa_score(fleiss_kappa),
                        sample_size=len(annotations_df),
                        reviewers_involved=list(reviewers),
                        calculation_timestamp=calculation_time,
                        confidence_interval=None
                    ))
            
            # Calculate Cohen's kappa for top reviewer pairs
            if len(reviewers) >= 2:
                reviewer_pairs = []
                for i, r1 in enumerate(reviewers):
                    for r2 in reviewers[i+1:]:
                        reviewer_pairs.append((r1, r2))
                
                # Calculate for up to 3 most active pairs
                reviewer_annotation_counts = annotations_df['reviewer_id'].value_counts()
                top_reviewers = reviewer_annotation_counts.head(4).index.tolist()
                
                for r1 in top_reviewers:
                    for r2 in top_reviewers:
                        if r1 < r2:  # Avoid duplicates
                            cohens_kappa = self.agreement_calculator.calculate_cohens_kappa(
                                annotations_df, r1, r2
                            )
                            
                            if cohens_kappa is not None:
                                agreement_metrics.append(AgreementMetrics(
                                    metric_type=f"cohens_kappa_{r1}_{r2}",
                                    score=cohens_kappa,
                                    interpretation=self.agreement_calculator.interpret_kappa_score(cohens_kappa),
                                    sample_size=len(annotations_df),
                                    reviewers_involved=[r1, r2],
                                    calculation_timestamp=calculation_time,
                                    confidence_interval=None
                                ))
            
            # Store metrics in database
            self._store_agreement_metrics(agreement_metrics)
            
            return agreement_metrics
            
        except Exception as e:
            logger.error(f"Error calculating inter-annotator agreement: {e}")
            return []
    
    def calculate_reviewer_metrics(self, reviewer_id: str = None, days_back: int = 30) -> List[ReviewerMetrics]:
        """
        Calculate performance metrics for reviewers.
        
        Args:
            reviewer_id: Specific reviewer ID (if None, calculates for all)
            days_back: Number of days back to include
            
        Returns:
            List of ReviewerMetrics objects
        """
        try:
            cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            
            # Build query
            query = '''
                SELECT * FROM annotations 
                WHERE timestamp > ?
            '''
            params = [cutoff_date]
            
            if reviewer_id:
                query += ' AND reviewer_id = ?'
                params.append(reviewer_id)
            
            query += ' ORDER BY timestamp'
            
            annotations_df = pd.read_sql_query(query, conn, params=params)
            conn.close()
            
            if annotations_df.empty:
                return []
            
            reviewer_metrics = []
            
            # Get list of reviewers to analyze
            reviewers_to_analyze = [reviewer_id] if reviewer_id else annotations_df['reviewer_id'].unique()
            
            for rid in reviewers_to_analyze:
                reviewer_annotations = annotations_df[annotations_df['reviewer_id'] == rid]
                
                if len(reviewer_annotations) < 5:  # Need minimum annotations
                    continue
                
                # Basic metrics
                total_annotations = len(reviewer_annotations)
                
                # Accuracy (if ground truth available)
                accuracy = 0.0
                gt_annotations = reviewer_annotations[reviewer_annotations['is_correct'].notna()]
                if not gt_annotations.empty:
                    accuracy = gt_annotations['is_correct'].mean()
                
                # Confidence metrics
                mean_confidence = reviewer_annotations['confidence'].mean()
                
                # Confidence calibration (correlation between confidence and correctness)
                confidence_calibration = 0.0
                if not gt_annotations.empty and len(gt_annotations) > 3:
                    try:
                        correlation, _ = stats.pearsonr(gt_annotations['confidence'], gt_annotations['is_correct'])
                        confidence_calibration = correlation if not np.isnan(correlation) else 0.0
                    except:
                        confidence_calibration = 0.0
                
                # Time metrics
                mean_time_per_annotation = reviewer_annotations['time_spent_seconds'].mean()
                
                # Consistency with other reviewers (simplified)
                consistency_score = self._calculate_reviewer_consistency(rid, annotations_df)
                
                # Bias score (simplified - based on brand bias)
                bias_metrics = self.bias_detector.detect_brand_bias(reviewer_annotations)
                bias_score = bias_metrics.get(rid, {}).get('bias_score', 0.0)
                
                # Quality level determination
                quality_level = self._determine_quality_level(accuracy, consistency_score)
                
                # Annotation velocity (annotations per day)
                date_range = (datetime.now() - datetime.fromisoformat(reviewer_annotations['timestamp'].min().replace('Z', '+00:00').replace('+00:00', ''))).days
                annotation_velocity = total_annotations / max(date_range, 1)
                
                metrics = ReviewerMetrics(
                    reviewer_id=rid,
                    total_annotations=total_annotations,
                    accuracy=accuracy,
                    mean_confidence=mean_confidence,
                    confidence_calibration=confidence_calibration,
                    mean_time_per_annotation=mean_time_per_annotation,
                    consistency_score=consistency_score,
                    bias_score=bias_score,
                    quality_level=quality_level,
                    annotation_velocity=annotation_velocity
                )
                
                reviewer_metrics.append(metrics)
            
            # Store metrics in database
            self._store_reviewer_metrics(reviewer_metrics)
            
            return reviewer_metrics
            
        except Exception as e:
            logger.error(f"Error calculating reviewer metrics: {e}")
            return []
    
    def _calculate_reviewer_consistency(self, reviewer_id: str, all_annotations_df: pd.DataFrame) -> float:
        """Calculate how consistent a reviewer is with other reviewers."""
        reviewer_annotations = all_annotations_df[all_annotations_df['reviewer_id'] == reviewer_id]
        other_annotations = all_annotations_df[all_annotations_df['reviewer_id'] != reviewer_id]
        
        if reviewer_annotations.empty or other_annotations.empty:
            return 0.0
        
        # Find items this reviewer annotated that others also annotated
        reviewer_items = set(reviewer_annotations['wiki_index'])
        other_items = set(other_annotations['wiki_index'])
        common_items = reviewer_items & other_items
        
        if len(common_items) < 3:
            return 0.0
        
        agreements = 0
        total_comparisons = 0
        
        for wiki_index in common_items:
            reviewer_selection = reviewer_annotations[reviewer_annotations['wiki_index'] == wiki_index]['selected_fcc_id'].iloc[0]
            
            other_item_annotations = other_annotations[other_annotations['wiki_index'] == wiki_index]
            
            for _, other_annotation in other_item_annotations.iterrows():
                if reviewer_selection == other_annotation['selected_fcc_id']:
                    agreements += 1
                total_comparisons += 1
        
        return agreements / total_comparisons if total_comparisons > 0 else 0.0
    
    def _determine_quality_level(self, accuracy: float, consistency: float) -> QualityLevel:
        """Determine quality level based on accuracy and consistency."""
        overall_score = (accuracy * 0.6) + (consistency * 0.4)  # Weight accuracy more
        
        if overall_score >= 0.95:
            return QualityLevel.EXCELLENT
        elif overall_score >= 0.85:
            return QualityLevel.GOOD
        elif overall_score >= 0.75:
            return QualityLevel.ACCEPTABLE
        elif overall_score >= 0.65:
            return QualityLevel.NEEDS_IMPROVEMENT
        else:
            return QualityLevel.POOR
    
    def detect_annotation_biases(self, days_back: int = 30) -> Dict[str, Any]:
        """
        Detect various types of annotation biases.
        
        Args:
            days_back: Number of days back to analyze
            
        Returns:
            Dictionary containing bias analysis results
        """
        try:
            cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            annotations_df = pd.read_sql_query('''
                SELECT * FROM annotations 
                WHERE timestamp > ?
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            conn.close()
            
            if annotations_df.empty:
                return {'error': 'No annotations found in the specified period'}
            
            bias_analysis = {
                'analysis_period_days': days_back,
                'total_annotations': len(annotations_df),
                'reviewers_analyzed': list(annotations_df['reviewer_id'].unique()),
                'method_bias': self.bias_detector.detect_method_bias(annotations_df),
                'brand_bias': self.bias_detector.detect_brand_bias(annotations_df),
                'confidence_bias': self.bias_detector.detect_confidence_bias(annotations_df)
            }
            
            return bias_analysis
            
        except Exception as e:
            logger.error(f"Error detecting annotation biases: {e}")
            return {'error': str(e)}
    
    def _store_agreement_metrics(self, metrics: List[AgreementMetrics]):
        """Store agreement metrics in database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            for metric in metrics:
                metric_dict = metric.to_dict()
                
                cursor.execute('''
                    INSERT INTO agreement_metrics (
                        metric_type, score, interpretation, sample_size,
                        reviewers_involved, calculation_timestamp, confidence_interval
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (
                    metric_dict['metric_type'],
                    metric_dict['score'],
                    metric_dict['interpretation'],
                    metric_dict['sample_size'],
                    json.dumps(metric_dict['reviewers_involved']),
                    metric_dict['calculation_timestamp'],
                    json.dumps(metric_dict['confidence_interval'])
                ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing agreement metrics: {e}")
    
    def _store_reviewer_metrics(self, metrics: List[ReviewerMetrics]):
        """Store reviewer metrics in database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            calculation_date = datetime.now().isoformat()
            
            for metric in metrics:
                cursor.execute('''
                    INSERT INTO reviewer_metrics (
                        reviewer_id, calculation_date, total_annotations, accuracy,
                        mean_confidence, confidence_calibration, mean_time_per_annotation,
                        consistency_score, bias_score, quality_level, annotation_velocity
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    metric.reviewer_id,
                    calculation_date,
                    metric.total_annotations,
                    metric.accuracy,
                    metric.mean_confidence,
                    metric.confidence_calibration,
                    metric.mean_time_per_annotation,
                    metric.consistency_score,
                    metric.bias_score,
                    metric.quality_level.value,
                    metric.annotation_velocity
                ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing reviewer metrics: {e}")
    
    def generate_quality_report(self, days_back: int = 30) -> Dict[str, Any]:
        """
        Generate comprehensive annotation quality report.
        
        Args:
            days_back: Number of days to include in report
            
        Returns:
            Comprehensive quality report
        """
        try:
            # Calculate all metrics
            agreement_metrics = self.calculate_inter_annotator_agreement(days_back)
            reviewer_metrics = self.calculate_reviewer_metrics(days_back=days_back)
            bias_analysis = self.detect_annotation_biases(days_back)
            
            # Get basic statistics
            cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            annotations_df = pd.read_sql_query('''
                SELECT * FROM annotations 
                WHERE timestamp > ?
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            conn.close()
            
            # Calculate overall statistics
            overall_stats = {}
            if not annotations_df.empty:
                overall_stats = {
                    'total_annotations': len(annotations_df),
                    'unique_reviewers': len(annotations_df['reviewer_id'].unique()),
                    'unique_items_annotated': len(annotations_df['wiki_index'].unique()),
                    'average_confidence': annotations_df['confidence'].mean(),
                    'average_time_per_annotation': annotations_df['time_spent_seconds'].mean(),
                    'annotation_types': annotations_df['annotation_type'].value_counts().to_dict()
                }
                
                # Ground truth statistics
                gt_annotations = annotations_df[annotations_df['is_correct'].notna()]
                if not gt_annotations.empty:
                    overall_stats['overall_accuracy'] = gt_annotations['is_correct'].mean()
                    overall_stats['ground_truth_coverage'] = len(gt_annotations) / len(annotations_df)
            
            # Generate recommendations
            recommendations = self._generate_quality_recommendations(
                agreement_metrics, reviewer_metrics, bias_analysis, overall_stats
            )
            
            report = {
                'report_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'analysis_period_days': days_back,
                    'report_type': 'annotation_quality_assessment'
                },
                'overall_statistics': overall_stats,
                'inter_annotator_agreement': [metric.to_dict() for metric in agreement_metrics],
                'reviewer_performance': [metric.to_dict() for metric in reviewer_metrics],
                'bias_analysis': bias_analysis,
                'quality_recommendations': recommendations,
                'quality_summary': self._create_quality_summary(agreement_metrics, reviewer_metrics, overall_stats)
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating quality report: {e}")
            return {'error': str(e)}
    
    def _generate_quality_recommendations(self, agreement_metrics: List[AgreementMetrics],
                                        reviewer_metrics: List[ReviewerMetrics],
                                        bias_analysis: Dict[str, Any],
                                        overall_stats: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate actionable quality improvement recommendations."""
        recommendations = []
        
        # Agreement-based recommendations
        if agreement_metrics:
            avg_agreement = np.mean([m.score for m in agreement_metrics if 'kappa' not in m.metric_type])
            
            if avg_agreement < 0.7:
                recommendations.append({
                    'priority': 'high',
                    'category': 'agreement',
                    'title': 'Improve Inter-Annotator Agreement',
                    'description': f'Current average agreement: {avg_agreement:.1%}',
                    'actions': [
                        'Conduct reviewer training sessions',
                        'Develop clearer annotation guidelines',
                        'Implement regular calibration exercises',
                        'Review and update annotation criteria'
                    ]
                })
        
        # Reviewer performance recommendations
        poor_performers = [m for m in reviewer_metrics if m.quality_level == QualityLevel.POOR]
        if poor_performers:
            recommendations.append({
                'priority': 'high',
                'category': 'reviewer_performance',
                'title': 'Address Poor Reviewer Performance',
                'description': f'{len(poor_performers)} reviewers need improvement',
                'actions': [
                    'Provide additional training for underperforming reviewers',
                    'Implement mentoring programs',
                    'Review annotation workload distribution',
                    'Consider performance-based task assignment'
                ]
            })
        
        # Bias-based recommendations
        if 'brand_bias' in bias_analysis:
            high_bias_reviewers = [
                rid for rid, metrics in bias_analysis['brand_bias'].items()
                if metrics.get('bias_score', 0) > 0.3
            ]
            
            if high_bias_reviewers:
                recommendations.append({
                    'priority': 'medium',
                    'category': 'bias_reduction',
                    'title': 'Reduce Annotation Bias',
                    'description': f'{len(high_bias_reviewers)} reviewers show significant bias',
                    'actions': [
                        'Implement blind annotation protocols',
                        'Rotate annotation assignments across brands',
                        'Provide bias awareness training',
                        'Use consensus building for difficult cases'
                    ]
                })
        
        # Coverage recommendations
        if overall_stats.get('ground_truth_coverage', 0) < 0.3:
            recommendations.append({
                'priority': 'medium',
                'category': 'ground_truth',
                'title': 'Increase Ground Truth Coverage',
                'description': f"Only {overall_stats.get('ground_truth_coverage', 0):.1%} of annotations have ground truth",
                'actions': [
                    'Prioritize annotations with known ground truth',
                    'Expand ground truth dataset',
                    'Implement ground truth verification workflows',
                    'Use expert reviewers for ground truth creation'
                ]
            })
        
        return recommendations
    
    def _create_quality_summary(self, agreement_metrics: List[AgreementMetrics],
                               reviewer_metrics: List[ReviewerMetrics],
                               overall_stats: Dict[str, Any]) -> Dict[str, Any]:
        """Create high-level quality summary."""
        summary = {
            'overall_quality_status': 'UNKNOWN',
            'key_metrics': {},
            'areas_of_concern': [],
            'strengths': []
        }
        
        # Calculate overall quality score
        quality_scores = []
        
        # Agreement score
        if agreement_metrics:
            avg_agreement = np.mean([m.score for m in agreement_metrics if 'kappa' not in m.metric_type])
            quality_scores.append(avg_agreement)
            summary['key_metrics']['average_agreement'] = f"{avg_agreement:.1%}"
        
        # Reviewer performance score
        if reviewer_metrics:
            avg_accuracy = np.mean([m.accuracy for m in reviewer_metrics])
            avg_consistency = np.mean([m.consistency_score for m in reviewer_metrics])
            reviewer_score = (avg_accuracy * 0.6) + (avg_consistency * 0.4)
            quality_scores.append(reviewer_score)
            summary['key_metrics']['average_accuracy'] = f"{avg_accuracy:.1%}"
            summary['key_metrics']['average_consistency'] = f"{avg_consistency:.1%}"
        
        # Overall quality determination
        if quality_scores:
            overall_quality = np.mean(quality_scores)
            
            if overall_quality >= 0.85:
                summary['overall_quality_status'] = 'EXCELLENT'
                summary['strengths'].append('High overall annotation quality')
            elif overall_quality >= 0.75:
                summary['overall_quality_status'] = 'GOOD'
                summary['strengths'].append('Good annotation quality with room for improvement')
            elif overall_quality >= 0.65:
                summary['overall_quality_status'] = 'ACCEPTABLE'
                summary['areas_of_concern'].append('Moderate quality - improvement needed')
            else:
                summary['overall_quality_status'] = 'NEEDS_IMPROVEMENT'
                summary['areas_of_concern'].append('Low quality - immediate attention required')
        
        # Identify specific concerns
        if agreement_metrics:
            low_agreement = [m for m in agreement_metrics if m.score < 0.7]
            if low_agreement:
                summary['areas_of_concern'].append(f'Low inter-annotator agreement ({len(low_agreement)} metrics)')
        
        if reviewer_metrics:
            inconsistent_reviewers = [m for m in reviewer_metrics if m.consistency_score < 0.7]
            if inconsistent_reviewers:
                summary['areas_of_concern'].append(f'{len(inconsistent_reviewers)} reviewers with low consistency')
        
        return summary
    
    def create_quality_control_session(self, session_type: str, participants: List[str],
                                     items_to_review: List[int] = None) -> str:
        """
        Create a quality control session for collaborative review.
        
        Args:
            session_type: Type of session (calibration, consensus, training)
            participants: List of reviewer IDs participating
            items_to_review: Optional list of wiki_index items to review
            
        Returns:
            Session ID for tracking
        """
        try:
            session_id = f"qc_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{session_type}"
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO quality_sessions (
                    session_id, session_type, start_time, participants, 
                    items_reviewed, consensus_reached, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                session_id,
                session_type,
                datetime.now().isoformat(),
                json.dumps(participants),
                len(items_to_review) if items_to_review else 0,
                0,
                json.dumps({'items_to_review': items_to_review or []})
            ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Created quality control session {session_id}")
            return session_id
            
        except Exception as e:
            logger.error(f"Error creating quality control session: {e}")
            return ""


# Convenience functions for easy integration
def create_annotation_record(reviewer_id: str, wiki_index: int, selected_fcc_id: str,
                           confidence: float, brand_norm: str, device_norm: str,
                           annotation_type: str = "manual_match",
                           rationale: str = "", time_spent: int = 0,
                           ground_truth: str = None) -> AnnotationRecord:
    """
    Convenience function to create an AnnotationRecord.
    
    Args:
        reviewer_id: ID of the reviewer
        wiki_index: Wiki entry index
        selected_fcc_id: Selected FCC ID
        confidence: Confidence score (0-1)
        brand_norm: Normalized brand name
        device_norm: Normalized device name
        annotation_type: Type of annotation
        rationale: Reviewer's rationale
        time_spent: Time spent in seconds
        ground_truth: Known ground truth if available
        
    Returns:
        AnnotationRecord object
    """
    annotation_id = f"{reviewer_id}_{wiki_index}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    return AnnotationRecord(
        annotation_id=annotation_id,
        timestamp=datetime.now(),
        reviewer_id=reviewer_id,
        wiki_index=wiki_index,
        annotation_type=AnnotationType(annotation_type),
        selected_fcc_id=selected_fcc_id,
        confidence=confidence,
        rationale=rationale,
        time_spent_seconds=time_spent,
        brand_norm=brand_norm,
        device_norm=device_norm,
        candidate_fcc_ids=[],
        ground_truth_fcc_id=ground_truth,
        is_correct=None if not ground_truth else (selected_fcc_id == ground_truth),
        metadata={}
    )


if __name__ == "__main__":
    # Example usage and testing
    print("Annotation Quality Assurance System")
    print("=" * 40)
    
    # Initialize quality manager
    qm = AnnotationQualityManager("test_quality.db")
    
    # Simulate some annotations for testing
    print("Adding test annotations...")
    
    test_data = [
        ("reviewer_1", 1, "fcc_123", 0.9, "brand_a", "device_1", "fcc_123"),
        ("reviewer_2", 1, "fcc_123", 0.8, "brand_a", "device_1", "fcc_123"),
        ("reviewer_1", 2, "fcc_456", 0.7, "brand_b", "device_2", "fcc_789"),
        ("reviewer_2", 2, "fcc_789", 0.9, "brand_b", "device_2", "fcc_789"),
        ("reviewer_3", 1, "fcc_123", 0.85, "brand_a", "device_1", "fcc_123"),
    ]
    
    for reviewer_id, wiki_index, selected_fcc_id, confidence, brand_norm, device_norm, ground_truth in test_data:
        annotation = create_annotation_record(
            reviewer_id, wiki_index, selected_fcc_id, confidence,
            brand_norm, device_norm, ground_truth=ground_truth
        )
        qm.add_annotation(annotation)
    
    # Calculate agreement metrics
    print("\nCalculating inter-annotator agreement...")
    agreement_metrics = qm.calculate_inter_annotator_agreement()
    
    for metric in agreement_metrics:
        print(f"  {metric.metric_type}: {metric.score:.3f} ({metric.interpretation})")
    
    # Calculate reviewer metrics
    print("\nCalculating reviewer performance...")
    reviewer_metrics = qm.calculate_reviewer_metrics()
    
    for metric in reviewer_metrics:
        print(f"  {metric.reviewer_id}: Accuracy={metric.accuracy:.1%}, Consistency={metric.consistency_score:.1%}")
    
    # Generate quality report
    print("\nGenerating quality report...")
    report = qm.generate_quality_report()
    
    print(f"  Overall Status: {report['quality_summary']['overall_quality_status']}")
    print(f"  Total Annotations: {report['overall_statistics']['total_annotations']}")
    
    if report['quality_recommendations']:
        print(f"  Recommendations: {len(report['quality_recommendations'])} items")
    
    print("\nQuality assessment completed!")