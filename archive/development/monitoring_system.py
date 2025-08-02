"""
Production Monitoring System for Router Matching

This module provides comprehensive real-time monitoring, performance tracking,
and quality assurance for the router matching system in production environments.

Key Features:
- Real-time accuracy monitoring with drift detection
- Method performance comparison and trend analysis
- Confidence score calibration tracking
- Edge case identification and handling
- System performance metrics (speed, throughput)
- Automated alerting for quality degradation
- Production feedback loop integration

Usage:
    from monitoring_system import ProductionMonitor
    
    monitor = ProductionMonitor()
    monitor.start_monitoring()
    
    # Track individual predictions
    monitor.log_prediction(wiki_entry, prediction_result)
    
    # Generate daily/weekly reports
    report = monitor.generate_performance_report()
"""

import os
import json
import time
import threading
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, asdict
from collections import defaultdict, deque
import pandas as pd
import numpy as np
import logging
from enum import Enum
import sqlite3
import warnings
warnings.filterwarnings('ignore')

# Optional imports for monitoring features
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

logger = logging.getLogger(__name__)


class AlertLevel(Enum):
    """Alert severity levels for monitoring system."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class MetricType(Enum):
    """Types of metrics tracked by the monitoring system."""
    ACCURACY = "accuracy"
    CONFIDENCE = "confidence"
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    ERROR_RATE = "error_rate"
    DRIFT = "drift"


@dataclass
class PredictionLog:
    """Log entry for a single prediction."""
    timestamp: datetime
    wiki_index: int
    brand_norm: str
    device_norm: str
    method_used: str
    predicted_fcc_id: str
    confidence_score: float
    ground_truth_fcc_id: Optional[str]
    is_correct: Optional[bool]
    processing_time_ms: float
    candidate_count: int
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'wiki_index': self.wiki_index,
            'brand_norm': self.brand_norm,
            'device_norm': self.device_norm,
            'method_used': self.method_used,
            'predicted_fcc_id': self.predicted_fcc_id,
            'confidence_score': self.confidence_score,
            'ground_truth_fcc_id': self.ground_truth_fcc_id,
            'is_correct': self.is_correct,
            'processing_time_ms': self.processing_time_ms,
            'candidate_count': self.candidate_count,
            'metadata': json.dumps(self.metadata)
        }


@dataclass
class PerformanceMetrics:
    """Real-time performance metrics."""
    timestamp: datetime
    window_duration_minutes: int
    total_predictions: int
    accuracy: float
    mean_confidence: float
    median_latency_ms: float
    throughput_per_minute: float
    error_rate: float
    method_breakdown: Dict[str, int]
    confidence_distribution: Dict[str, float]  # quartiles
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DriftMetrics:
    """Metrics for detecting data/concept drift."""
    timestamp: datetime
    period_days: int
    accuracy_trend: List[float]  # Daily accuracy over period
    confidence_trend: List[float]  # Daily mean confidence
    brand_distribution_shift: float  # KL divergence
    confidence_calibration_error: float  # ECE
    new_brands_count: int
    new_devices_count: int
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RealTimeTracker:
    """Real-time performance tracking with sliding windows."""
    
    def __init__(self, window_size_minutes: int = 60):
        self.window_size = timedelta(minutes=window_size_minutes)
        self.predictions = deque()
        self.lock = threading.Lock()
    
    def add_prediction(self, prediction: PredictionLog):
        """Add a new prediction to the tracking window."""
        with self.lock:
            self.predictions.append(prediction)
            self._cleanup_old_predictions()
    
    def _cleanup_old_predictions(self):
        """Remove predictions outside the tracking window."""
        cutoff_time = datetime.now() - self.window_size
        while self.predictions and self.predictions[0].timestamp < cutoff_time:
            self.predictions.popleft()
    
    def get_current_metrics(self) -> PerformanceMetrics:
        """Calculate current performance metrics for the tracking window."""
        with self.lock:
            self._cleanup_old_predictions()
            
            if not self.predictions:
                return PerformanceMetrics(
                    timestamp=datetime.now(),
                    window_duration_minutes=self.window_size.total_seconds() / 60,
                    total_predictions=0,
                    accuracy=0.0,
                    mean_confidence=0.0,
                    median_latency_ms=0.0,
                    throughput_per_minute=0.0,
                    error_rate=0.0,
                    method_breakdown={},
                    confidence_distribution={}
                )
            
            predictions = list(self.predictions)
            total = len(predictions)
            
            # Accuracy calculation
            accuracy = 0.0
            accurate_count = 0
            total_with_gt = 0
            for p in predictions:
                if p.is_correct is not None:
                    total_with_gt += 1
                    if p.is_correct:
                        accurate_count += 1
            if total_with_gt > 0:
                accuracy = accurate_count / total_with_gt
            
            # Confidence metrics
            confidences = [p.confidence_score for p in predictions]
            mean_confidence = np.mean(confidences) if confidences else 0.0
            
            # Latency metrics
            latencies = [p.processing_time_ms for p in predictions]
            median_latency = np.median(latencies) if latencies else 0.0
            
            # Throughput
            window_minutes = self.window_size.total_seconds() / 60
            throughput = total / window_minutes
            
            # Error rate (failed predictions)
            error_count = sum(1 for p in predictions if p.predicted_fcc_id == "")
            error_rate = error_count / total if total > 0 else 0.0
            
            # Method breakdown
            method_counts = defaultdict(int)
            for p in predictions:
                method_counts[p.method_used] += 1
            
            # Confidence distribution (quartiles)
            conf_dist = {}
            if confidences:
                conf_dist = {
                    'q25': float(np.percentile(confidences, 25)),
                    'q50': float(np.percentile(confidences, 50)),
                    'q75': float(np.percentile(confidences, 75)),
                    'mean': float(mean_confidence)
                }
            
            return PerformanceMetrics(
                timestamp=datetime.now(),
                window_duration_minutes=int(window_minutes),
                total_predictions=total,
                accuracy=accuracy,
                mean_confidence=mean_confidence,
                median_latency_ms=median_latency,
                throughput_per_minute=throughput,
                error_rate=error_rate,
                method_breakdown=dict(method_counts),
                confidence_distribution=conf_dist
            )


class DriftDetector:
    """Detect data drift and concept drift in the matching system."""
    
    def __init__(self, baseline_window_days: int = 30, detection_window_days: int = 7):
        self.baseline_window = timedelta(days=baseline_window_days)
        self.detection_window = timedelta(days=detection_window_days)
        self.historical_metrics = []
    
    def calculate_drift_metrics(self, predictions: List[PredictionLog]) -> DriftMetrics:
        """Calculate drift metrics comparing recent vs baseline performance."""
        now = datetime.now()
        baseline_cutoff = now - self.baseline_window
        recent_cutoff = now - self.detection_window
        
        # Split predictions into baseline and recent
        baseline_preds = [p for p in predictions if baseline_cutoff <= p.timestamp < recent_cutoff]
        recent_preds = [p for p in predictions if p.timestamp >= recent_cutoff]
        
        if not baseline_preds or not recent_preds:
            return DriftMetrics(
                timestamp=now,
                period_days=self.detection_window.days,
                accuracy_trend=[],
                confidence_trend=[],
                brand_distribution_shift=0.0,
                confidence_calibration_error=0.0,
                new_brands_count=0,
                new_devices_count=0
            )
        
        # Calculate daily accuracy and confidence trends
        accuracy_trend = self._calculate_daily_accuracy(recent_preds)
        confidence_trend = self._calculate_daily_confidence(recent_preds)
        
        # Brand distribution shift (simplified using unique brands)
        baseline_brands = set(p.brand_norm for p in baseline_preds)
        recent_brands = set(p.brand_norm for p in recent_preds)
        brand_shift = len(recent_brands - baseline_brands) / len(baseline_brands) if baseline_brands else 0.0
        
        # Confidence calibration error (simplified ECE)
        calibration_error = self._calculate_calibration_error(recent_preds)
        
        # New entities count
        new_brands = len(recent_brands - baseline_brands)
        baseline_devices = set(f"{p.brand_norm}:{p.device_norm}" for p in baseline_preds)
        recent_devices = set(f"{p.brand_norm}:{p.device_norm}" for p in recent_preds)
        new_devices = len(recent_devices - baseline_devices)
        
        return DriftMetrics(
            timestamp=now,
            period_days=self.detection_window.days,
            accuracy_trend=accuracy_trend,
            confidence_trend=confidence_trend,
            brand_distribution_shift=brand_shift,
            confidence_calibration_error=calibration_error,
            new_brands_count=new_brands,
            new_devices_count=new_devices
        )
    
    def _calculate_daily_accuracy(self, predictions: List[PredictionLog]) -> List[float]:
        """Calculate daily accuracy over the detection window."""
        daily_accuracy = []
        
        # Group predictions by day
        by_day = defaultdict(list)
        for p in predictions:
            day_key = p.timestamp.date()
            by_day[day_key].append(p)
        
        # Calculate accuracy for each day
        for day in sorted(by_day.keys()):
            day_preds = by_day[day]
            correct = sum(1 for p in day_preds if p.is_correct is True)
            total_with_gt = sum(1 for p in day_preds if p.is_correct is not None)
            
            if total_with_gt > 0:
                daily_accuracy.append(correct / total_with_gt)
        
        return daily_accuracy
    
    def _calculate_daily_confidence(self, predictions: List[PredictionLog]) -> List[float]:
        """Calculate daily mean confidence over the detection window."""
        daily_confidence = []
        
        # Group predictions by day
        by_day = defaultdict(list)
        for p in predictions:
            day_key = p.timestamp.date()
            by_day[day_key].append(p)
        
        # Calculate mean confidence for each day
        for day in sorted(by_day.keys()):
            day_preds = by_day[day]
            confidences = [p.confidence_score for p in day_preds]
            if confidences:
                daily_confidence.append(np.mean(confidences))
        
        return daily_confidence
    
    def _calculate_calibration_error(self, predictions: List[PredictionLog]) -> float:
        """Calculate Expected Calibration Error (ECE)."""
        preds_with_gt = [p for p in predictions if p.is_correct is not None]
        if len(preds_with_gt) < 10:  # Need minimum samples
            return 0.0
        
        # Create bins for confidence scores
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        total_samples = len(preds_with_gt)
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find predictions in this confidence bin
            in_bin = [
                p for p in preds_with_gt 
                if bin_lower <= p.confidence_score < bin_upper
            ]
            
            if not in_bin:
                continue
            
            # Calculate bin accuracy and confidence
            bin_accuracy = np.mean([p.is_correct for p in in_bin])
            bin_confidence = np.mean([p.confidence_score for p in in_bin])
            bin_weight = len(in_bin) / total_samples
            
            # Add to ECE
            ece += bin_weight * abs(bin_accuracy - bin_confidence)
        
        return ece


class AlertManager:
    """Manage alerts and notifications for the monitoring system."""
    
    def __init__(self, alert_config: Dict[str, Any] = None):
        self.alert_config = alert_config or self._default_alert_config()
        self.active_alerts = {}
        self.alert_history = []
        
    def _default_alert_config(self) -> Dict[str, Any]:
        """Default alert thresholds and configurations."""
        return {
            'accuracy_warning_threshold': 0.7,
            'accuracy_critical_threshold': 0.6,
            'confidence_warning_threshold': 0.5,
            'latency_warning_threshold_ms': 5000,
            'latency_critical_threshold_ms': 10000,
            'error_rate_warning_threshold': 0.1,
            'error_rate_critical_threshold': 0.2,
            'drift_warning_threshold': 0.2,
            'drift_critical_threshold': 0.4,
            'alert_cooldown_minutes': 30
        }
    
    def check_alerts(self, metrics: PerformanceMetrics, drift_metrics: DriftMetrics = None) -> List[Dict[str, Any]]:
        """Check metrics against thresholds and generate alerts."""
        alerts = []
        now = datetime.now()
        
        # Accuracy alerts
        if metrics.accuracy < self.alert_config['accuracy_critical_threshold']:
            alert = self._create_alert(
                AlertLevel.CRITICAL,
                "Low Accuracy",
                f"Accuracy dropped to {metrics.accuracy:.1%}",
                {'current_accuracy': metrics.accuracy, 'threshold': self.alert_config['accuracy_critical_threshold']}
            )
            alerts.append(alert)
        elif metrics.accuracy < self.alert_config['accuracy_warning_threshold']:
            alert = self._create_alert(
                AlertLevel.WARNING,
                "Declining Accuracy",
                f"Accuracy at {metrics.accuracy:.1%}",
                {'current_accuracy': metrics.accuracy, 'threshold': self.alert_config['accuracy_warning_threshold']}
            )
            alerts.append(alert)
        
        # Confidence alerts
        if metrics.mean_confidence < self.alert_config['confidence_warning_threshold']:
            alert = self._create_alert(
                AlertLevel.WARNING,
                "Low Confidence",
                f"Mean confidence at {metrics.mean_confidence:.1%}",
                {'current_confidence': metrics.mean_confidence, 'threshold': self.alert_config['confidence_warning_threshold']}
            )
            alerts.append(alert)
        
        # Latency alerts
        if metrics.median_latency_ms > self.alert_config['latency_critical_threshold_ms']:
            alert = self._create_alert(
                AlertLevel.CRITICAL,
                "High Latency",
                f"Median latency: {metrics.median_latency_ms:.0f}ms",
                {'current_latency': metrics.median_latency_ms, 'threshold': self.alert_config['latency_critical_threshold_ms']}
            )
            alerts.append(alert)
        elif metrics.median_latency_ms > self.alert_config['latency_warning_threshold_ms']:
            alert = self._create_alert(
                AlertLevel.WARNING,
                "Elevated Latency",
                f"Median latency: {metrics.median_latency_ms:.0f}ms",
                {'current_latency': metrics.median_latency_ms, 'threshold': self.alert_config['latency_warning_threshold_ms']}
            )
            alerts.append(alert)
        
        # Error rate alerts
        if metrics.error_rate > self.alert_config['error_rate_critical_threshold']:
            alert = self._create_alert(
                AlertLevel.CRITICAL,
                "High Error Rate",
                f"Error rate: {metrics.error_rate:.1%}",
                {'current_error_rate': metrics.error_rate, 'threshold': self.alert_config['error_rate_critical_threshold']}
            )
            alerts.append(alert)
        elif metrics.error_rate > self.alert_config['error_rate_warning_threshold']:
            alert = self._create_alert(
                AlertLevel.WARNING,
                "Elevated Error Rate",
                f"Error rate: {metrics.error_rate:.1%}",
                {'current_error_rate': metrics.error_rate, 'threshold': self.alert_config['error_rate_warning_threshold']}
            )
            alerts.append(alert)
        
        # Drift alerts
        if drift_metrics:
            if drift_metrics.brand_distribution_shift > self.alert_config['drift_critical_threshold']:
                alert = self._create_alert(
                    AlertLevel.CRITICAL,
                    "Significant Data Drift",
                    f"Brand distribution shift: {drift_metrics.brand_distribution_shift:.1%}",
                    {'drift_score': drift_metrics.brand_distribution_shift, 'threshold': self.alert_config['drift_critical_threshold']}
                )
                alerts.append(alert)
            elif drift_metrics.brand_distribution_shift > self.alert_config['drift_warning_threshold']:
                alert = self._create_alert(
                    AlertLevel.WARNING,
                    "Data Drift Detected",
                    f"Brand distribution shift: {drift_metrics.brand_distribution_shift:.1%}",
                    {'drift_score': drift_metrics.brand_distribution_shift, 'threshold': self.alert_config['drift_warning_threshold']}
                )
                alerts.append(alert)
        
        # Filter alerts by cooldown period
        filtered_alerts = []
        for alert in alerts:
            alert_key = f"{alert['level']}:{alert['title']}"
            last_alert_time = self.active_alerts.get(alert_key)
            
            if not last_alert_time or (now - last_alert_time).total_seconds() > self.alert_config['alert_cooldown_minutes'] * 60:
                filtered_alerts.append(alert)
                self.active_alerts[alert_key] = now
        
        # Store in history
        self.alert_history.extend(filtered_alerts)
        
        return filtered_alerts
    
    def _create_alert(self, level: AlertLevel, title: str, message: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a standardized alert object."""
        return {
            'timestamp': datetime.now().isoformat(),
            'level': level.value,
            'title': title,
            'message': message,
            'data': data
        }


class ProductionMonitor:
    """
    Main production monitoring system for router matching.
    
    Integrates real-time tracking, drift detection, and alerting
    to provide comprehensive monitoring of the matching system.
    """
    
    def __init__(self, db_path: str = "monitoring.db", 
                 monitoring_config: Dict[str, Any] = None):
        """
        Initialize the production monitoring system.
        
        Args:
            db_path: Path to SQLite database for persistent storage
            monitoring_config: Configuration for monitoring parameters
        """
        self.db_path = db_path
        self.config = monitoring_config or self._default_config()
        
        # Initialize components
        self.real_time_tracker = RealTimeTracker(self.config.get('window_size_minutes', 60))
        self.drift_detector = DriftDetector(
            self.config.get('baseline_window_days', 30),
            self.config.get('detection_window_days', 7)
        )
        self.alert_manager = AlertManager(self.config.get('alert_config'))
        
        # State
        self.is_monitoring = False
        self.monitoring_thread = None
        self.prediction_buffer = []
        self.buffer_lock = threading.Lock()
        
        # Initialize database
        self._init_database()
        
        logger.info("ProductionMonitor initialized")
    
    def _default_config(self) -> Dict[str, Any]:
        """Default monitoring configuration."""
        return {
            'window_size_minutes': 60,
            'baseline_window_days': 30,
            'detection_window_days': 7,
            'monitoring_interval_seconds': 300,  # 5 minutes
            'buffer_flush_size': 100,
            'enable_system_metrics': True,
            'alert_config': {}
        }
    
    def _init_database(self):
        """Initialize SQLite database for persistent storage."""
        conn = sqlite3.connect(self.db_path)
        
        # Create predictions table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                wiki_index INTEGER NOT NULL,
                brand_norm TEXT NOT NULL,
                device_norm TEXT NOT NULL,
                method_used TEXT NOT NULL,
                predicted_fcc_id TEXT NOT NULL,
                confidence_score REAL NOT NULL,
                ground_truth_fcc_id TEXT,
                is_correct INTEGER,
                processing_time_ms REAL NOT NULL,
                candidate_count INTEGER NOT NULL,
                metadata TEXT
            )
        ''')
        
        # Create metrics table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS performance_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                window_duration_minutes INTEGER NOT NULL,
                total_predictions INTEGER NOT NULL,
                accuracy REAL NOT NULL,
                mean_confidence REAL NOT NULL,
                median_latency_ms REAL NOT NULL,
                throughput_per_minute REAL NOT NULL,
                error_rate REAL NOT NULL,
                method_breakdown TEXT,
                confidence_distribution TEXT
            )
        ''')
        
        # Create drift metrics table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS drift_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                period_days INTEGER NOT NULL,
                accuracy_trend TEXT,
                confidence_trend TEXT,
                brand_distribution_shift REAL NOT NULL,
                confidence_calibration_error REAL NOT NULL,
                new_brands_count INTEGER NOT NULL,
                new_devices_count INTEGER NOT NULL
            )
        ''')
        
        # Create alerts table
        conn.execute('''
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                level TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                data TEXT,
                acknowledged INTEGER DEFAULT 0
            )
        ''')
        
        # Create indexes
        conn.execute('CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(timestamp)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_predictions_wiki_index ON predictions(wiki_index)')
        conn.execute('CREATE INDEX IF NOT EXISTS idx_metrics_timestamp ON performance_metrics(timestamp)')
        
        conn.commit()
        conn.close()
        
        logger.info("Database initialized successfully")
    
    def log_prediction(self, wiki_entry: Dict[str, Any], prediction_result: Dict[str, Any], 
                      ground_truth: str = None, processing_time_ms: float = 0):
        """
        Log a prediction for monitoring and analysis.
        
        Args:
            wiki_entry: Dictionary with wiki entry data (brand_norm, device_norm, etc.)
            prediction_result: Dictionary with prediction results (fcc_id, confidence, method, etc.)
            ground_truth: Known ground truth FCC ID if available
            processing_time_ms: Processing time in milliseconds
        """
        try:
            # Create prediction log
            prediction = PredictionLog(
                timestamp=datetime.now(),
                wiki_index=wiki_entry.get('wiki_index', 0),
                brand_norm=wiki_entry.get('brand_norm', ''),
                device_norm=wiki_entry.get('device_norm', ''),
                method_used=prediction_result.get('method', 'unknown'),
                predicted_fcc_id=prediction_result.get('fcc_id', ''),
                confidence_score=prediction_result.get('confidence', 0.0),
                ground_truth_fcc_id=ground_truth,
                is_correct=None if not ground_truth else (prediction_result.get('fcc_id') == ground_truth),
                processing_time_ms=processing_time_ms,
                candidate_count=prediction_result.get('candidate_count', 0),
                metadata=prediction_result.get('metadata', {})
            )
            
            # Add to real-time tracker
            self.real_time_tracker.add_prediction(prediction)
            
            # Add to buffer for database storage
            with self.buffer_lock:
                self.prediction_buffer.append(prediction)
                
                # Flush buffer if it gets too large
                if len(self.prediction_buffer) >= self.config.get('buffer_flush_size', 100):
                    self._flush_prediction_buffer()
                    
        except Exception as e:
            logger.error(f"Error logging prediction: {e}")
    
    def _flush_prediction_buffer(self):
        """Flush prediction buffer to database."""
        if not self.prediction_buffer:
            return
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Insert all buffered predictions
            for pred in self.prediction_buffer:
                pred_dict = pred.to_dict()
                cursor.execute('''
                    INSERT INTO predictions (
                        timestamp, wiki_index, brand_norm, device_norm, method_used,
                        predicted_fcc_id, confidence_score, ground_truth_fcc_id, is_correct,
                        processing_time_ms, candidate_count, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    pred_dict['timestamp'], pred_dict['wiki_index'], pred_dict['brand_norm'],
                    pred_dict['device_norm'], pred_dict['method_used'], pred_dict['predicted_fcc_id'],
                    pred_dict['confidence_score'], pred_dict['ground_truth_fcc_id'], pred_dict['is_correct'],
                    pred_dict['processing_time_ms'], pred_dict['candidate_count'], pred_dict['metadata']
                ))
            
            conn.commit()
            conn.close()
            
            logger.info(f"Flushed {len(self.prediction_buffer)} predictions to database")
            self.prediction_buffer.clear()
            
        except Exception as e:
            logger.error(f"Error flushing prediction buffer: {e}")
    
    def start_monitoring(self):
        """Start the continuous monitoring process."""
        if self.is_monitoring:
            logger.warning("Monitoring already started")
            return
        
        self.is_monitoring = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitoring_thread.start()
        
        logger.info("Production monitoring started")
    
    def stop_monitoring(self):
        """Stop the monitoring process."""
        self.is_monitoring = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=10)
        
        # Flush any remaining predictions
        with self.buffer_lock:
            self._flush_prediction_buffer()
        
        logger.info("Production monitoring stopped")
    
    def _monitoring_loop(self):
        """Main monitoring loop that runs in a separate thread."""
        while self.is_monitoring:
            try:
                # Get current metrics
                current_metrics = self.real_time_tracker.get_current_metrics()
                
                # Store metrics in database
                self._store_performance_metrics(current_metrics)
                
                # Calculate drift metrics (less frequently)
                if datetime.now().minute % 30 == 0:  # Every 30 minutes
                    drift_metrics = self._calculate_current_drift()
                    if drift_metrics:
                        self._store_drift_metrics(drift_metrics)
                    
                    # Check for alerts
                    alerts = self.alert_manager.check_alerts(current_metrics, drift_metrics)
                    if alerts:
                        self._handle_alerts(alerts)
                else:
                    # Check alerts without drift metrics
                    alerts = self.alert_manager.check_alerts(current_metrics)
                    if alerts:
                        self._handle_alerts(alerts)
                
                # System metrics (if enabled)
                if self.config.get('enable_system_metrics', True) and HAS_PSUTIL:
                    self._log_system_metrics()
                
                # Sleep until next monitoring cycle
                time.sleep(self.config.get('monitoring_interval_seconds', 300))
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(60)  # Wait a minute before retrying
    
    def _store_performance_metrics(self, metrics: PerformanceMetrics):
        """Store performance metrics in database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO performance_metrics (
                    timestamp, window_duration_minutes, total_predictions, accuracy,
                    mean_confidence, median_latency_ms, throughput_per_minute, error_rate,
                    method_breakdown, confidence_distribution
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                metrics.timestamp.isoformat(),
                metrics.window_duration_minutes,
                metrics.total_predictions,
                metrics.accuracy,
                metrics.mean_confidence,
                metrics.median_latency_ms,
                metrics.throughput_per_minute,
                metrics.error_rate,
                json.dumps(metrics.method_breakdown),
                json.dumps(metrics.confidence_distribution)
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing performance metrics: {e}")
    
    def _calculate_current_drift(self) -> Optional[DriftMetrics]:
        """Calculate drift metrics from recent database records."""
        try:
            conn = sqlite3.connect(self.db_path)
            
            # Load recent predictions
            lookback_days = max(self.drift_detector.baseline_window.days, 
                              self.drift_detector.detection_window.days) + 7
            cutoff_date = (datetime.now() - timedelta(days=lookback_days)).isoformat()
            
            df = pd.read_sql_query('''
                SELECT * FROM predictions 
                WHERE timestamp > ? 
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            
            conn.close()
            
            if df.empty:
                return None
            
            # Convert to PredictionLog objects
            predictions = []
            for _, row in df.iterrows():
                predictions.append(PredictionLog(
                    timestamp=datetime.fromisoformat(row['timestamp']),
                    wiki_index=row['wiki_index'],
                    brand_norm=row['brand_norm'],
                    device_norm=row['device_norm'],
                    method_used=row['method_used'],
                    predicted_fcc_id=row['predicted_fcc_id'],
                    confidence_score=row['confidence_score'],
                    ground_truth_fcc_id=row['ground_truth_fcc_id'],
                    is_correct=None if row['is_correct'] is None else bool(row['is_correct']),
                    processing_time_ms=row['processing_time_ms'],
                    candidate_count=row['candidate_count'],
                    metadata=json.loads(row['metadata']) if row['metadata'] else {}
                ))
            
            return self.drift_detector.calculate_drift_metrics(predictions)
            
        except Exception as e:
            logger.error(f"Error calculating drift metrics: {e}")
            return None
    
    def _store_drift_metrics(self, drift_metrics: DriftMetrics):
        """Store drift metrics in database."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO drift_metrics (
                    timestamp, period_days, accuracy_trend, confidence_trend,
                    brand_distribution_shift, confidence_calibration_error,
                    new_brands_count, new_devices_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                drift_metrics.timestamp.isoformat(),
                drift_metrics.period_days,
                json.dumps(drift_metrics.accuracy_trend),
                json.dumps(drift_metrics.confidence_trend),
                drift_metrics.brand_distribution_shift,
                drift_metrics.confidence_calibration_error,
                drift_metrics.new_brands_count,
                drift_metrics.new_devices_count
            ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error storing drift metrics: {e}")
    
    def _handle_alerts(self, alerts: List[Dict[str, Any]]):
        """Handle generated alerts (log and store)."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            for alert in alerts:
                cursor.execute('''
                    INSERT INTO alerts (timestamp, level, title, message, data)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    alert['timestamp'],
                    alert['level'],
                    alert['title'],
                    alert['message'],
                    json.dumps(alert['data'])
                ))
                
                # Log alert
                level_map = {'info': logging.INFO, 'warning': logging.WARNING, 'critical': logging.CRITICAL}
                logger.log(level_map.get(alert['level'], logging.INFO), 
                          f"ALERT [{alert['level'].upper()}] {alert['title']}: {alert['message']}")
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error handling alerts: {e}")
    
    def _log_system_metrics(self):
        """Log system performance metrics."""
        try:
            # CPU and memory usage
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            
            logger.info(f"System metrics - CPU: {cpu_percent}%, Memory: {memory.percent}%")
            
        except Exception as e:
            logger.error(f"Error logging system metrics: {e}")
    
    def generate_performance_report(self, days_back: int = 7) -> Dict[str, Any]:
        """
        Generate a comprehensive performance report.
        
        Args:
            days_back: Number of days to include in the report
            
        Returns:
            Comprehensive performance report
        """
        try:
            cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            
            # Load predictions
            predictions_df = pd.read_sql_query('''
                SELECT * FROM predictions 
                WHERE timestamp > ? 
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            
            # Load performance metrics
            metrics_df = pd.read_sql_query('''
                SELECT * FROM performance_metrics 
                WHERE timestamp > ? 
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            
            # Load drift metrics
            drift_df = pd.read_sql_query('''
                SELECT * FROM drift_metrics 
                WHERE timestamp > ? 
                ORDER BY timestamp
            ''', conn, params=(cutoff_date,))
            
            # Load alerts
            alerts_df = pd.read_sql_query('''
                SELECT * FROM alerts 
                WHERE timestamp > ? 
                ORDER BY timestamp DESC
            ''', conn, params=(cutoff_date,))
            
            conn.close()
            
            # Generate report
            report = {
                'report_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'period_days': days_back,
                    'total_predictions': len(predictions_df)
                },
                'overall_performance': self._analyze_overall_performance(predictions_df),
                'method_comparison': self._analyze_method_performance(predictions_df),
                'temporal_trends': self._analyze_temporal_trends(metrics_df),
                'drift_analysis': self._analyze_drift_trends(drift_df),
                'alert_summary': self._analyze_alerts(alerts_df),
                'recommendations': self._generate_performance_recommendations(predictions_df, metrics_df, drift_df)
            }
            
            return report
            
        except Exception as e:
            logger.error(f"Error generating performance report: {e}")
            return {'error': str(e)}
    
    def _analyze_overall_performance(self, predictions_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze overall system performance."""
        if predictions_df.empty:
            return {'error': 'No predictions data available'}
        
        # Convert timestamps
        predictions_df['timestamp'] = pd.to_datetime(predictions_df['timestamp'])
        
        # Overall metrics
        total_predictions = len(predictions_df)
        
        # Accuracy metrics (only for predictions with ground truth)
        gt_predictions = predictions_df[predictions_df['is_correct'].notna()]
        overall_accuracy = gt_predictions['is_correct'].mean() if not gt_predictions.empty else 0
        
        # Confidence metrics
        mean_confidence = predictions_df['confidence_score'].mean()
        confidence_std = predictions_df['confidence_score'].std()
        
        # Latency metrics
        mean_latency = predictions_df['processing_time_ms'].mean()
        p95_latency = predictions_df['processing_time_ms'].quantile(0.95)
        
        # Error rate
        error_rate = (predictions_df['predicted_fcc_id'] == '').mean()
        
        return {
            'total_predictions': total_predictions,
            'overall_accuracy': overall_accuracy,
            'mean_confidence': mean_confidence,
            'confidence_std': confidence_std,
            'mean_latency_ms': mean_latency,
            'p95_latency_ms': p95_latency,
            'error_rate': error_rate,
            'ground_truth_coverage': len(gt_predictions) / total_predictions if total_predictions > 0 else 0
        }
    
    def _analyze_method_performance(self, predictions_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze performance by method."""
        if predictions_df.empty:
            return {}
        
        method_stats = {}
        
        for method in predictions_df['method_used'].unique():
            method_df = predictions_df[predictions_df['method_used'] == method]
            gt_method_df = method_df[method_df['is_correct'].notna()]
            
            method_stats[method] = {
                'count': len(method_df),
                'accuracy': gt_method_df['is_correct'].mean() if not gt_method_df.empty else 0,
                'mean_confidence': method_df['confidence_score'].mean(),
                'mean_latency_ms': method_df['processing_time_ms'].mean(),
                'error_rate': (method_df['predicted_fcc_id'] == '').mean()
            }
        
        return method_stats
    
    def _analyze_temporal_trends(self, metrics_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze temporal trends in performance."""
        if metrics_df.empty:
            return {'error': 'No metrics data available'}
        
        metrics_df['timestamp'] = pd.to_datetime(metrics_df['timestamp'])
        metrics_df = metrics_df.sort_values('timestamp')
        
        # Calculate trends
        accuracy_trend = metrics_df['accuracy'].diff().mean()
        confidence_trend = metrics_df['mean_confidence'].diff().mean()
        latency_trend = metrics_df['median_latency_ms'].diff().mean()
        
        return {
            'accuracy_trend': accuracy_trend,
            'confidence_trend': confidence_trend,
            'latency_trend': latency_trend,
            'peak_throughput': metrics_df['throughput_per_minute'].max(),
            'avg_throughput': metrics_df['throughput_per_minute'].mean()
        }
    
    def _analyze_drift_trends(self, drift_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze drift trends."""
        if drift_df.empty:
            return {'error': 'No drift data available'}
        
        drift_df['timestamp'] = pd.to_datetime(drift_df['timestamp'])
        drift_df = drift_df.sort_values('timestamp')
        
        latest_drift = drift_df.iloc[-1] if not drift_df.empty else None
        
        return {
            'latest_brand_distribution_shift': latest_drift['brand_distribution_shift'] if latest_drift is not None else 0,
            'latest_calibration_error': latest_drift['confidence_calibration_error'] if latest_drift is not None else 0,
            'new_brands_recent': latest_drift['new_brands_count'] if latest_drift is not None else 0,
            'new_devices_recent': latest_drift['new_devices_count'] if latest_drift is not None else 0,
            'drift_trend': drift_df['brand_distribution_shift'].diff().mean() if len(drift_df) > 1 else 0
        }
    
    def _analyze_alerts(self, alerts_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze alert patterns."""
        if alerts_df.empty:
            return {'total_alerts': 0}
        
        return {
            'total_alerts': len(alerts_df),
            'critical_alerts': (alerts_df['level'] == 'critical').sum(),
            'warning_alerts': (alerts_df['level'] == 'warning').sum(),
            'info_alerts': (alerts_df['level'] == 'info').sum(),
            'most_common_alert': alerts_df['title'].value_counts().index[0] if not alerts_df.empty else None
        }
    
    def _generate_performance_recommendations(self, predictions_df: pd.DataFrame, 
                                            metrics_df: pd.DataFrame, 
                                            drift_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Generate performance improvement recommendations."""
        recommendations = []
        
        if not predictions_df.empty:
            # Accuracy recommendations
            gt_predictions = predictions_df[predictions_df['is_correct'].notna()]
            if not gt_predictions.empty:
                accuracy = gt_predictions['is_correct'].mean()
                if accuracy < 0.8:
                    recommendations.append({
                        'priority': 'high',
                        'category': 'accuracy',
                        'title': 'Improve Matching Accuracy',
                        'description': f'Current accuracy: {accuracy:.1%}',
                        'actions': [
                            'Review and retrain matching algorithms',
                            'Increase manual annotation coverage',
                            'Analyze common failure patterns'
                        ]
                    })
            
            # Confidence recommendations
            mean_confidence = predictions_df['confidence_score'].mean()
            if mean_confidence < 0.7:
                recommendations.append({
                    'priority': 'medium',
                    'category': 'confidence',
                    'title': 'Improve Confidence Calibration',
                    'description': f'Mean confidence: {mean_confidence:.1%}',
                    'actions': [
                        'Recalibrate confidence scoring',
                        'Improve feature engineering',
                        'Consider ensemble confidence methods'
                    ]
                })
            
            # Performance recommendations
            mean_latency = predictions_df['processing_time_ms'].mean()
            if mean_latency > 2000:
                recommendations.append({
                    'priority': 'medium',
                    'category': 'performance',
                    'title': 'Optimize Processing Speed',
                    'description': f'Mean latency: {mean_latency:.0f}ms',
                    'actions': [
                        'Profile and optimize bottlenecks',
                        'Consider caching strategies',
                        'Optimize embedding computations'
                    ]
                })
        
        return recommendations
    
    def get_current_status(self) -> Dict[str, Any]:
        """Get current monitoring status and real-time metrics."""
        current_metrics = self.real_time_tracker.get_current_metrics()
        
        # Get recent alerts
        recent_alerts = []
        try:
            conn = sqlite3.connect(self.db_path)
            recent_alerts_df = pd.read_sql_query('''
                SELECT * FROM alerts 
                WHERE timestamp > ? 
                ORDER BY timestamp DESC 
                LIMIT 10
            ''', conn, params=[(datetime.now() - timedelta(hours=24)).isoformat()])
            
            if not recent_alerts_df.empty:
                recent_alerts = recent_alerts_df.to_dict('records')
            
            conn.close()
            
        except Exception as e:
            logger.error(f"Error fetching recent alerts: {e}")
        
        return {
            'monitoring_active': self.is_monitoring,
            'current_metrics': current_metrics.to_dict(),
            'recent_alerts': recent_alerts,
            'buffer_size': len(self.prediction_buffer)
        }


# Convenience function for easy integration
def start_production_monitoring(config: Dict[str, Any] = None) -> ProductionMonitor:
    """
    Start production monitoring with default configuration.
    
    Args:
        config: Optional monitoring configuration
        
    Returns:
        Configured and started ProductionMonitor instance
    """
    monitor = ProductionMonitor(monitoring_config=config)
    monitor.start_monitoring()
    return monitor


if __name__ == "__main__":
    # Example usage
    print("Production Monitoring System")
    print("=" * 40)
    
    # Initialize monitor
    monitor = ProductionMonitor()
    
    # Start monitoring
    monitor.start_monitoring()
    
    # Simulate some predictions for testing
    import random
    import time as time_module
    
    print("Simulating predictions...")
    for i in range(10):
        wiki_entry = {
            'wiki_index': i,
            'brand_norm': f'brand_{i % 3}',
            'device_norm': f'device_{i}'
        }
        
        prediction_result = {
            'method': 'ensemble',
            'fcc_id': f'test_fcc_{i}',
            'confidence': random.uniform(0.5, 0.95),
            'candidate_count': random.randint(5, 20)
        }
        
        ground_truth = f'test_fcc_{i}' if random.random() > 0.2 else f'other_fcc_{i}'
        
        monitor.log_prediction(wiki_entry, prediction_result, ground_truth, random.uniform(100, 1000))
        time_module.sleep(0.1)
    
    # Get current status
    status = monitor.get_current_status()
    print(f"\nCurrent Status:")
    print(f"  Monitoring Active: {status['monitoring_active']}")
    print(f"  Total Predictions: {status['current_metrics']['total_predictions']}")
    print(f"  Accuracy: {status['current_metrics']['accuracy']:.1%}")
    print(f"  Mean Confidence: {status['current_metrics']['mean_confidence']:.1%}")
    
    # Wait a bit then stop
    time_module.sleep(5)
    monitor.stop_monitoring()
    
    print("\nMonitoring stopped.")