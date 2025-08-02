"""
Validation Workflow for Router Matching Consolidation

This module provides comprehensive validation and quality assurance for the
consolidated router matching results. It includes multiple validation layers,
quality checks, and recommendations for improving match quality.

Key Features:
- Multi-layer validation pipeline
- Statistical quality analysis
- Anomaly detection for potential errors
- Performance benchmarking against ground truth
- Automated quality scoring and recommendations
- Export validation reports and recommendations

Usage:
    from validation_workflow import ValidationPipeline
    
    validator = ValidationPipeline()
    report = validator.validate_consolidated_results("consolidated_results.csv")
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set
import json
import logging
from dataclasses import dataclass, asdict
from enum import Enum

logger = logging.getLogger(__name__)


class ValidationLevel(Enum):
    """Validation severity levels."""
    CRITICAL = "critical"
    WARNING = "warning" 
    INFO = "info"


class QualityScore(Enum):
    """Overall quality assessment scores."""
    EXCELLENT = "excellent"     # 90-100%
    GOOD = "good"              # 80-89%
    SATISFACTORY = "satisfactory"  # 70-79%
    NEEDS_IMPROVEMENT = "needs_improvement"  # 60-69%
    POOR = "poor"              # <60%


@dataclass
class ValidationIssue:
    """Represents a validation issue found in the data."""
    level: ValidationLevel
    category: str
    description: str
    wiki_indices: List[int]
    count: int
    recommendation: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'level': self.level.value,
            'category': self.category,
            'description': self.description,
            'affected_entries': len(self.wiki_indices),
            'sample_wiki_indices': self.wiki_indices[:10],  # Show first 10 as sample
            'count': self.count,
            'recommendation': self.recommendation
        }


@dataclass
class QualityMetrics:
    """Comprehensive quality metrics for the consolidated results."""
    total_entries: int
    completeness_score: float
    confidence_score: float
    consistency_score: float
    accuracy_score: float
    overall_score: float
    quality_grade: QualityScore
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ValidationPipeline:
    """
    Comprehensive validation pipeline for consolidated router matching results.
    
    This class performs multiple validation checks and generates detailed
    quality reports with actionable recommendations.
    """
    
    def __init__(self, output_dir: str = "validation_output"):
        """
        Initialize the validation pipeline.
        
        Args:
            output_dir: Directory for validation outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.issues: List[ValidationIssue] = []
        self.metrics: Optional[QualityMetrics] = None
        
        logger.info(f"Initialized ValidationPipeline with output dir: {self.output_dir}")
    
    def validate_consolidated_results(self, results_file: str) -> Dict[str, Any]:
        """
        Run complete validation on consolidated results.
        
        Args:
            results_file: Path to consolidated results CSV file
            
        Returns:
            Comprehensive validation report
        """
        logger.info(f"Starting validation of {results_file}")
        start_time = datetime.now()
        
        # Load data
        df = pd.read_csv(results_file)
        logger.info(f"Loaded {len(df)} consolidated entries")
        
        # Clear previous results
        self.issues = []
        
        # Run validation checks
        self._validate_data_completeness(df)
        self._validate_data_consistency(df)
        self._validate_confidence_scores(df)
        self._validate_source_integrity(df)
        self._validate_decision_logic(df)
        self._validate_ground_truth_performance(df)
        self._detect_anomalies(df)
        self._validate_brand_device_patterns(df)
        
        # Calculate quality metrics
        self.metrics = self._calculate_quality_metrics(df)
        
        # Generate recommendations
        recommendations = self._generate_recommendations()
        
        # Create comprehensive report
        processing_time = (datetime.now() - start_time).total_seconds()
        
        report = {
            'validation_metadata': {
                'timestamp': datetime.now().isoformat(),
                'results_file': results_file,
                'total_entries_validated': len(df),
                'processing_time_seconds': processing_time,
                'validation_version': '1.0'
            },
            'quality_metrics': self.metrics.to_dict() if self.metrics else {},
            'validation_issues': {
                'critical_count': len([i for i in self.issues if i.level == ValidationLevel.CRITICAL]),
                'warning_count': len([i for i in self.issues if i.level == ValidationLevel.WARNING]),
                'info_count': len([i for i in self.issues if i.level == ValidationLevel.INFO]),
                'total_issues': len(self.issues),
                'issues': [issue.to_dict() for issue in self.issues]
            },
            'recommendations': recommendations,
            'validation_summary': self._create_validation_summary(df)
        }
        
        # Export report
        self._export_validation_report(report)
        
        # Print summary
        self._print_validation_summary(report)
        
        return report
    
    def _validate_data_completeness(self, df: pd.DataFrame):
        """Validate data completeness across all required fields."""
        logger.info("Validating data completeness...")
        
        # Required fields validation
        required_fields = ['wiki_index', 'brand_norm', 'device_norm']
        for field in required_fields:
            missing = df[df[field].isna() | (df[field] == '')].index.tolist()
            if missing:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.CRITICAL,
                    category="data_completeness",
                    description=f"Missing required field '{field}'",
                    wiki_indices=df.loc[missing, 'wiki_index'].tolist(),
                    count=len(missing),
                    recommendation=f"Review data pipeline to ensure '{field}' is always populated"
                ))
        
        # Final decision completeness
        no_final_decision = df[df['final_fcc_id'].isna() | (df['final_fcc_id'] == '')].index.tolist()
        if no_final_decision:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="data_completeness",
                description="Entries without final FCC ID decision",
                wiki_indices=df.loc[no_final_decision, 'wiki_index'].tolist(),
                count=len(no_final_decision),
                recommendation="Review these entries for potential manual annotation or improved automated matching"
            ))
        
        # Source attribution completeness
        no_source = df[df['final_source'].isna() | (df['final_source'] == '')].index.tolist()
        if no_source:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="data_completeness",
                description="Entries without source attribution",
                wiki_indices=df.loc[no_source, 'wiki_index'].tolist(),
                count=len(no_source),
                recommendation="Ensure all consolidation decisions include proper source tracking"
            ))
    
    def _validate_data_consistency(self, df: pd.DataFrame):
        """Validate internal data consistency."""
        logger.info("Validating data consistency...")
        
        # Confidence score consistency
        if 'final_confidence' in df.columns:
            invalid_confidence = df[
                (df['final_confidence'] < 0) | 
                (df['final_confidence'] > 1) |
                df['final_confidence'].isna()
            ].index.tolist()
            
            if invalid_confidence:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.CRITICAL,
                    category="data_consistency",
                    description="Invalid confidence scores (not between 0-1)",
                    wiki_indices=df.loc[invalid_confidence, 'wiki_index'].tolist(),
                    count=len(invalid_confidence),
                    recommendation="Validate confidence score calculation logic"
                ))
        
        # Source consistency validation
        manual_source_inconsistency = df[
            (df['final_source'] == 'manual_review') & 
            (df['manual_fcc_id'].isna() | (df['manual_fcc_id'] == ''))
        ].index.tolist()
        
        if manual_source_inconsistency:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="data_consistency",
                description="Manual source claimed but no manual FCC ID provided",
                wiki_indices=df.loc[manual_source_inconsistency, 'wiki_index'].tolist(),
                count=len(manual_source_inconsistency),
                recommendation="Review consolidation logic for manual annotation handling"
            ))
        
        # Duplicate wiki_index check
        duplicates = df[df.duplicated(subset=['wiki_index'], keep=False)]
        if not duplicates.empty:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.CRITICAL,
                category="data_consistency",
                description="Duplicate wiki_index entries found",
                wiki_indices=duplicates['wiki_index'].tolist(),
                count=len(duplicates),
                recommendation="Remove or consolidate duplicate entries"
            ))
    
    def _validate_confidence_scores(self, df: pd.DataFrame):
        """Validate confidence score distributions and patterns."""
        logger.info("Validating confidence scores...")
        
        if 'final_confidence' not in df.columns:
            return
        
        # Very low confidence matches
        very_low_conf = df[df['final_confidence'] < 0.3].index.tolist()
        if very_low_conf:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="confidence_scores",
                description="Very low confidence matches (<0.3)",
                wiki_indices=df.loc[very_low_conf, 'wiki_index'].tolist(),
                count=len(very_low_conf),
                recommendation="Consider excluding very low confidence matches or requiring manual review"
            ))
        
        # Suspicious confidence patterns
        # Check for too many exact confidence values (might indicate hardcoded values)
        confidence_counts = df['final_confidence'].value_counts()
        suspicious_values = confidence_counts[confidence_counts > len(df) * 0.1].index.tolist()
        
        if suspicious_values:
            affected_indices = []
            for val in suspicious_values:
                affected_indices.extend(df[df['final_confidence'] == val]['wiki_index'].tolist())
            
            self.issues.append(ValidationIssue(
                level=ValidationLevel.INFO,
                category="confidence_scores",
                description=f"Suspicious confidence value concentrations: {suspicious_values}",
                wiki_indices=affected_indices[:50],  # Limit to first 50
                count=len(affected_indices),
                recommendation="Review confidence calculation to ensure proper distribution"
            ))
    
    def _validate_source_integrity(self, df: pd.DataFrame):
        """Validate source integrity and attribution."""
        logger.info("Validating source integrity...")
        
        # Check for valid source values
        valid_sources = ['automated_ensemble', 'automated_hybrid', 'automated_faiss', 
                        'manual_review', 'manual_validation', 'ground_truth']
        
        invalid_sources = df[~df['final_source'].isin(valid_sources)].index.tolist()
        if invalid_sources:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="source_integrity",
                description=f"Invalid source values found",
                wiki_indices=df.loc[invalid_sources, 'wiki_index'].tolist(),
                count=len(invalid_sources),
                recommendation="Standardize source value vocabulary"
            ))
        
        # Check for missing decision rationale
        missing_rationale = df[
            df['decision_rationale'].isna() | 
            (df['decision_rationale'] == '')
        ].index.tolist()
        
        if missing_rationale:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.INFO,
                category="source_integrity",
                description="Missing decision rationale",
                wiki_indices=df.loc[missing_rationale, 'wiki_index'].tolist(),
                count=len(missing_rationale),
                recommendation="Add decision rationale to improve audit trail"
            ))
    
    def _validate_decision_logic(self, df: pd.DataFrame):
        """Validate consolidation decision logic."""
        logger.info("Validating decision logic...")
        
        # Check conflict resolution consistency
        if 'has_conflict' in df.columns:
            unresolved_conflicts = df[
                (df['has_conflict'] == True) & 
                (df['final_fcc_id'].isna() | (df['final_fcc_id'] == ''))
            ].index.tolist()
            
            if unresolved_conflicts:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.WARNING,
                    category="decision_logic",
                    description="Conflicts detected but not resolved",
                    wiki_indices=df.loc[unresolved_conflicts, 'wiki_index'].tolist(),
                    count=len(unresolved_conflicts),
                    recommendation="Review conflict resolution logic to ensure all conflicts are addressed"
                ))
        
        # Check for logical inconsistencies in confidence vs source
        if 'final_confidence' in df.columns:
            # Manual sources should generally have high confidence
            low_conf_manual = df[
                (df['final_source'] == 'manual_review') & 
                (df['final_confidence'] < 0.6)
            ].index.tolist()
            
            if low_conf_manual:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.INFO,
                    category="decision_logic",
                    description="Manual review results with low confidence",
                    wiki_indices=df.loc[low_conf_manual, 'wiki_index'].tolist(),
                    count=len(low_conf_manual),
                    recommendation="Review manual annotation quality or confidence calculation"
                ))
    
    def _validate_ground_truth_performance(self, df: pd.DataFrame):
        """Validate performance against ground truth data."""
        logger.info("Validating ground truth performance...")
        
        if 'known_fcc_id' not in df.columns:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.INFO,
                category="ground_truth",
                description="No ground truth data available for validation",
                wiki_indices=[],
                count=0,
                recommendation="Include ground truth data for performance validation"
            ))
            return
        
        # Calculate accuracy metrics
        gt_df = df[df['known_fcc_id'].notna() & (df['known_fcc_id'] != '')]
        
        if gt_df.empty:
            return
        
        # Overall accuracy
        correct_matches = gt_df[gt_df['final_fcc_id'] == gt_df['known_fcc_id']]
        accuracy = len(correct_matches) / len(gt_df)
        
        # Performance by confidence level
        high_conf_gt = gt_df[gt_df['final_confidence'] >= 0.8]
        if not high_conf_gt.empty:
            high_conf_accuracy = len(high_conf_gt[high_conf_gt['final_fcc_id'] == high_conf_gt['known_fcc_id']]) / len(high_conf_gt)
        else:
            high_conf_accuracy = 0
        
        # Identify consistently wrong predictions
        wrong_predictions = gt_df[gt_df['final_fcc_id'] != gt_df['known_fcc_id']]
        
        if accuracy < 0.8:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="ground_truth",
                description=f"Low overall accuracy: {accuracy:.1%}",
                wiki_indices=wrong_predictions['wiki_index'].tolist(),
                count=len(wrong_predictions),
                recommendation="Review and improve matching algorithms or manual annotation quality"
            ))
        
        if high_conf_accuracy < 0.9:
            high_conf_wrong = high_conf_gt[high_conf_gt['final_fcc_id'] != high_conf_gt['known_fcc_id']]
            self.issues.append(ValidationIssue(
                level=ValidationLevel.WARNING,
                category="ground_truth",
                description=f"High confidence predictions with low accuracy: {high_conf_accuracy:.1%}",
                wiki_indices=high_conf_wrong['wiki_index'].tolist(),
                count=len(high_conf_wrong),
                recommendation="Review confidence calculation - high confidence should correlate with high accuracy"
            ))
    
    def _detect_anomalies(self, df: pd.DataFrame):
        """Detect statistical anomalies and outliers."""
        logger.info("Detecting anomalies...")
        
        # Confidence score anomalies
        if 'final_confidence' in df.columns:
            q1 = df['final_confidence'].quantile(0.25)
            q3 = df['final_confidence'].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            outliers = df[
                (df['final_confidence'] < lower_bound) | 
                (df['final_confidence'] > upper_bound)
            ].index.tolist()
            
            if outliers:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.INFO,
                    category="anomalies",
                    description="Statistical outliers in confidence scores",
                    wiki_indices=df.loc[outliers, 'wiki_index'].tolist(),
                    count=len(outliers),
                    recommendation="Review outlier entries for data quality issues"
                ))
        
        # Unusual brand/device combinations
        brand_device_counts = df.groupby(['brand_norm', 'device_norm']).size()
        singleton_combinations = brand_device_counts[brand_device_counts == 1]
        
        if len(singleton_combinations) > len(df) * 0.8:
            self.issues.append(ValidationIssue(
                level=ValidationLevel.INFO,
                category="anomalies",
                description="High number of unique brand-device combinations",
                wiki_indices=[],
                count=len(singleton_combinations),
                recommendation="Verify data normalization and potential duplicates"
            ))
    
    def _validate_brand_device_patterns(self, df: pd.DataFrame):
        """Validate brand and device name patterns."""
        logger.info("Validating brand/device patterns...")
        
        # Check for suspicious patterns in brand names
        if 'brand_norm' in df.columns:
            # Very short brand names (might be errors)
            short_brands = df[df['brand_norm'].str.len() <= 2].index.tolist()
            if short_brands:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.INFO,
                    category="data_patterns",
                    description="Very short brand names detected",
                    wiki_indices=df.loc[short_brands, 'wiki_index'].tolist(),
                    count=len(short_brands),
                    recommendation="Review brand name normalization process"
                ))
            
            # Brands with numbers only
            numeric_brands = df[df['brand_norm'].str.match(r'^\d+$', na=False)].index.tolist()
            if numeric_brands:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.WARNING,
                    category="data_patterns",
                    description="Brand names that are only numbers",
                    wiki_indices=df.loc[numeric_brands, 'wiki_index'].tolist(),
                    count=len(numeric_brands),
                    recommendation="Check if these are valid brand names or data extraction errors"
                ))
        
        # Check device name patterns
        if 'device_norm' in df.columns:
            # Very long device names (might indicate concatenation errors)
            long_devices = df[df['device_norm'].str.len() > 50].index.tolist()
            if long_devices:
                self.issues.append(ValidationIssue(
                    level=ValidationLevel.INFO,
                    category="data_patterns",
                    description="Unusually long device names",
                    wiki_indices=df.loc[long_devices, 'wiki_index'].tolist(),
                    count=len(long_devices),
                    recommendation="Review device name extraction and normalization"
                ))
    
    def _calculate_quality_metrics(self, df: pd.DataFrame) -> QualityMetrics:
        """Calculate comprehensive quality metrics."""
        logger.info("Calculating quality metrics...")
        
        total_entries = len(df)
        
        # Completeness score (0-1)
        required_fields = ['wiki_index', 'brand_norm', 'device_norm', 'final_fcc_id']
        completeness_scores = []
        for field in required_fields:
            if field in df.columns:
                complete_count = len(df[df[field].notna() & (df[field] != '')])
                completeness_scores.append(complete_count / total_entries)
        
        completeness_score = np.mean(completeness_scores) if completeness_scores else 0
        
        # Confidence score (average final confidence)
        if 'final_confidence' in df.columns:
            confidence_score = df['final_confidence'].mean()
        else:
            confidence_score = 0
        
        # Consistency score (based on validation issues)
        critical_issues = len([i for i in self.issues if i.level == ValidationLevel.CRITICAL])
        warning_issues = len([i for i in self.issues if i.level == ValidationLevel.WARNING])
        
        # Penalize critical issues more heavily
        consistency_penalty = (critical_issues * 0.1) + (warning_issues * 0.05)
        consistency_score = max(0, 1 - consistency_penalty)
        
        # Accuracy score (from ground truth if available)
        accuracy_score = 0
        if 'known_fcc_id' in df.columns:
            gt_df = df[df['known_fcc_id'].notna() & (df['known_fcc_id'] != '')]
            if not gt_df.empty:
                correct_matches = len(gt_df[gt_df['final_fcc_id'] == gt_df['known_fcc_id']])
                accuracy_score = correct_matches / len(gt_df)
        
        # Overall score (weighted average)
        weights = {'completeness': 0.3, 'confidence': 0.2, 'consistency': 0.3, 'accuracy': 0.2}
        overall_score = (
            weights['completeness'] * completeness_score +
            weights['confidence'] * confidence_score +
            weights['consistency'] * consistency_score +
            weights['accuracy'] * accuracy_score
        )
        
        # Determine quality grade
        if overall_score >= 0.9:
            quality_grade = QualityScore.EXCELLENT
        elif overall_score >= 0.8:
            quality_grade = QualityScore.GOOD
        elif overall_score >= 0.7:
            quality_grade = QualityScore.SATISFACTORY
        elif overall_score >= 0.6:
            quality_grade = QualityScore.NEEDS_IMPROVEMENT
        else:
            quality_grade = QualityScore.POOR
        
        return QualityMetrics(
            total_entries=total_entries,
            completeness_score=completeness_score,
            confidence_score=confidence_score,
            consistency_score=consistency_score,
            accuracy_score=accuracy_score,
            overall_score=overall_score,
            quality_grade=quality_grade
        )
    
    def _generate_recommendations(self) -> List[Dict[str, Any]]:
        """Generate actionable recommendations based on validation results."""
        recommendations = []
        
        # High-priority recommendations based on critical issues
        critical_issues = [i for i in self.issues if i.level == ValidationLevel.CRITICAL]
        if critical_issues:
            recommendations.append({
                'priority': 'high',
                'category': 'data_quality',
                'title': 'Address Critical Data Quality Issues',
                'description': f'Found {len(critical_issues)} critical issues that must be resolved',
                'actions': [
                    'Review data pipeline for missing required fields',
                    'Fix duplicate entries and data consistency problems',
                    'Validate confidence score calculations'
                ]
            })
        
        # Performance recommendations
        if self.metrics and self.metrics.accuracy_score < 0.8:
            recommendations.append({
                'priority': 'high',
                'category': 'performance',
                'title': 'Improve Matching Accuracy',
                'description': f'Current accuracy: {self.metrics.accuracy_score:.1%}',
                'actions': [
                    'Review and tune matching algorithms',
                    'Increase manual annotation coverage',
                    'Improve training data quality',
                    'Consider ensemble method adjustments'
                ]
            })
        
        # Confidence recommendations
        if self.metrics and self.metrics.confidence_score < 0.7:
            recommendations.append({
                'priority': 'medium',
                'category': 'confidence',
                'title': 'Improve Confidence Estimation',
                'description': f'Average confidence: {self.metrics.confidence_score:.1%}',
                'actions': [
                    'Review confidence calculation methodology',
                    'Calibrate confidence scores against accuracy',
                    'Consider confidence boosting techniques'
                ]
            })
        
        # Coverage recommendations
        low_conf_issues = [i for i in self.issues if 'low confidence' in i.description.lower()]
        if low_conf_issues:
            recommendations.append({
                'priority': 'medium',
                'category': 'coverage',
                'title': 'Address Low Confidence Matches',
                'description': 'Significant number of low confidence matches detected',
                'actions': [
                    'Prioritize low confidence entries for manual review',
                    'Improve automated matching for difficult cases',
                    'Consider exclusion thresholds for very low confidence'
                ]
            })
        
        # Process recommendations
        if not critical_issues and self.metrics and self.metrics.overall_score >= 0.8:
            recommendations.append({
                'priority': 'low',
                'category': 'optimization',
                'title': 'Optimization Opportunities',
                'description': 'Good overall quality with room for optimization',
                'actions': [
                    'Fine-tune confidence thresholds',
                    'Optimize processing efficiency',
                    'Enhance reporting and monitoring'
                ]
            })
        
        return recommendations
    
    def _create_validation_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Create a high-level validation summary."""
        return {
            'overall_status': 'PASS' if self.metrics and self.metrics.overall_score >= 0.7 else 'NEEDS_ATTENTION',
            'key_statistics': {
                'total_entries': len(df),
                'completion_rate': f"{(len(df[df['final_fcc_id'].notna()]) / len(df) * 100):.1f}%" if len(df) > 0 else "0%",
                'average_confidence': f"{df['final_confidence'].mean():.3f}" if 'final_confidence' in df.columns else "N/A",
                'ground_truth_coverage': f"{(len(df[df['known_fcc_id'].notna()]) / len(df) * 100):.1f}%" if 'known_fcc_id' in df.columns else "N/A"
            },
            'issue_breakdown': {
                'critical': len([i for i in self.issues if i.level == ValidationLevel.CRITICAL]),
                'warning': len([i for i in self.issues if i.level == ValidationLevel.WARNING]),
                'info': len([i for i in self.issues if i.level == ValidationLevel.INFO])
            }
        }
    
    def _export_validation_report(self, report: Dict[str, Any]):
        """Export comprehensive validation report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # JSON report
        json_file = self.output_dir / f"validation_report_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # CSV summary of issues
        if self.issues:
            issues_data = []
            for issue in self.issues:
                issues_data.append({
                    'level': issue.level.value,
                    'category': issue.category,
                    'description': issue.description,
                    'affected_count': issue.count,
                    'recommendation': issue.recommendation
                })
            
            issues_df = pd.DataFrame(issues_data)
            csv_file = self.output_dir / f"validation_issues_{timestamp}.csv"
            issues_df.to_csv(csv_file, index=False)
        
        logger.info(f"Validation report exported to {self.output_dir}")
    
    def _print_validation_summary(self, report: Dict[str, Any]):
        """Print formatted validation summary."""
        print("\n" + "="*70)
        print("VALIDATION SUMMARY")
        print("="*70)
        
        summary = report['validation_summary']
        metrics = report['quality_metrics']
        issues = report['validation_issues']
        
        print(f"\nOVERALL STATUS: {summary['overall_status']}")
        if self.metrics:
            print(f"QUALITY GRADE: {self.metrics.quality_grade.value.upper()}")
            print(f"OVERALL SCORE: {self.metrics.overall_score:.1%}")
        
        print(f"\nKEY STATISTICS:")
        for key, value in summary['key_statistics'].items():
            print(f"  {key.replace('_', ' ').title()}: {value}")
        
        print(f"\nVALIDATION ISSUES:")
        print(f"  Critical: {issues['critical_count']}")
        print(f"  Warning: {issues['warning_count']}")
        print(f"  Info: {issues['info_count']}")
        print(f"  Total: {issues['total_issues']}")
        
        if report['recommendations']:
            print(f"\nTOP RECOMMENDATIONS:")
            for i, rec in enumerate(report['recommendations'][:3], 1):
                print(f"  {i}. {rec['title']} ({rec['priority']} priority)")
        
        print("\n" + "="*70)


def validate_production_results(results_file: str, 
                              output_dir: str = "validation_output") -> Dict[str, Any]:
    """
    Convenience function to validate production consolidation results.
    
    Args:
        results_file: Path to consolidated results CSV
        output_dir: Directory for validation outputs
        
    Returns:
        Comprehensive validation report
    """
    validator = ValidationPipeline(output_dir=output_dir)
    return validator.validate_consolidated_results(results_file)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python validation_workflow.py <consolidated_results.csv>")
        sys.exit(1)
    
    results_file = sys.argv[1]
    
    if not os.path.exists(results_file):
        print(f"Error: File {results_file} not found")
        sys.exit(1)
    
    print("Router Matching Results Validation")
    print("=" * 40)
    
    try:
        report = validate_production_results(results_file)
        print(f"\n✓ Validation completed successfully!")
        print(f"Check the validation_output directory for detailed reports.")
        
    except Exception as e:
        print(f"\n✗ Validation failed: {e}")
        import traceback
        traceback.print_exc()