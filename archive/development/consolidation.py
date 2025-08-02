"""
Final Output Consolidation System for Router Matching

This module combines automated matching results with manual annotations to create
a definitive, production-ready dataset. It handles conflicts, maintains audit trails,
and supports incremental updates.

Key features:
- Merges automated and manual results with configurable conflict resolution
- Maintains comprehensive audit trail of all decisions
- Supports incremental updates as new manual annotations arrive
- Exports multiple formats (CSV, JSON, database-ready)
- Validates data quality and consistency
- Generates performance metrics and statistics
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, asdict
from enum import Enum
import hashlib
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConflictResolutionStrategy(Enum):
    """Strategies for resolving conflicts between automated and manual annotations."""
    MANUAL_PRIORITY = "manual_priority"  # Manual always wins
    CONFIDENCE_BASED = "confidence_based"  # Higher confidence wins
    REVIEWER_PRIORITY = "reviewer_priority"  # Specific reviewers have priority
    HYBRID = "hybrid"  # Combines multiple factors


class AnnotationSource(Enum):
    """Source of annotation/match."""
    AUTOMATED_ENSEMBLE = "automated_ensemble"
    AUTOMATED_HYBRID = "automated_hybrid"
    AUTOMATED_FAISS = "automated_faiss"
    MANUAL_REVIEW = "manual_review"
    MANUAL_VALIDATION = "manual_validation"
    GROUND_TRUTH = "ground_truth"


@dataclass
class ConsolidatedMatch:
    """Represents a final consolidated match with full audit trail."""
    wiki_index: int
    brand_norm: str
    device_norm: str
    year: Optional[int]
    
    # Final decision
    final_fcc_id: Optional[str]
    final_confidence: float
    final_source: AnnotationSource
    
    # Automated results
    ensemble_fcc_id: Optional[str]
    ensemble_confidence: float
    hybrid_fcc_id: Optional[str]
    hybrid_confidence: float
    faiss_fcc_id: Optional[str]
    faiss_confidence: float
    
    # Manual annotations
    manual_fcc_id: Optional[str]
    manual_confidence: Optional[float]
    manual_is_correct: Optional[bool]
    manual_notes: Optional[str]
    reviewer_initials: Optional[str]
    
    # Ground truth (if available)
    known_fcc_id: Optional[str]
    
    # Audit trail
    decision_timestamp: datetime
    decision_rationale: str
    conflict_detected: bool
    conflict_resolution_method: Optional[str]
    
    # Quality metrics
    method_agreement_score: float
    confidence_variance: float
    
    # Version control
    version: int = 1
    last_updated: Optional[datetime] = None


@dataclass
class ConsolidationConfig:
    """Configuration for the consolidation process."""
    conflict_resolution_strategy: ConflictResolutionStrategy = ConflictResolutionStrategy.MANUAL_PRIORITY
    min_confidence_threshold: float = 0.5
    high_confidence_threshold: float = 0.8
    trusted_reviewers: List[str] = None
    output_formats: List[str] = None  # ['csv', 'json', 'parquet']
    audit_trail_enabled: bool = True
    version_control_enabled: bool = True
    backup_original_data: bool = True
    
    def __post_init__(self):
        if self.trusted_reviewers is None:
            self.trusted_reviewers = []
        if self.output_formats is None:
            self.output_formats = ['csv', 'json']


class ConsolidationMetrics:
    """Tracks and computes metrics for the consolidation process."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.total_entries = 0
        self.automated_only = 0
        self.manual_only = 0
        self.both_available = 0
        self.conflicts_detected = 0
        self.conflicts_resolved = 0
        self.high_confidence_matches = 0
        self.ground_truth_available = 0
        self.ground_truth_accuracy = 0.0
        self.method_agreements = {}
        self.confidence_distributions = {}
    
    def update(self, match: ConsolidatedMatch):
        """Update metrics with a new consolidated match."""
        self.total_entries += 1
        
        if match.final_source == AnnotationSource.MANUAL_REVIEW:
            if match.ensemble_fcc_id:
                self.both_available += 1
            else:
                self.manual_only += 1
        else:
            self.automated_only += 1
        
        if match.conflict_detected:
            self.conflicts_detected += 1
            if match.conflict_resolution_method:
                self.conflicts_resolved += 1
        
        if match.final_confidence >= 0.8:  # High confidence threshold
            self.high_confidence_matches += 1
        
        if match.known_fcc_id:
            self.ground_truth_available += 1
            if match.final_fcc_id == match.known_fcc_id:
                self.ground_truth_accuracy += 1
    
    def compute_final_accuracy(self) -> float:
        """Compute overall ground truth accuracy."""
        if self.ground_truth_available == 0:
            return 0.0
        return self.ground_truth_accuracy / self.ground_truth_available
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive metrics report."""
        return {
            'summary': {
                'total_entries': self.total_entries,
                'automated_only': self.automated_only,
                'manual_only': self.manual_only,
                'both_available': self.both_available,
                'conflicts_detected': self.conflicts_detected,
                'conflicts_resolved': self.conflicts_resolved,
                'conflict_resolution_rate': self.conflicts_resolved / max(1, self.conflicts_detected),
                'high_confidence_matches': self.high_confidence_matches,
                'high_confidence_rate': self.high_confidence_matches / max(1, self.total_entries)
            },
            'ground_truth_performance': {
                'entries_with_ground_truth': self.ground_truth_available,
                'ground_truth_coverage': self.ground_truth_available / max(1, self.total_entries),
                'overall_accuracy': self.compute_final_accuracy()
            },
            'data_coverage': {
                'automated_coverage': (self.automated_only + self.both_available) / max(1, self.total_entries),
                'manual_coverage': (self.manual_only + self.both_available) / max(1, self.total_entries),
                'dual_coverage': self.both_available / max(1, self.total_entries)
            }
        }


class DataQualityValidator:
    """Validates data quality and consistency in consolidated results."""
    
    def __init__(self, config: ConsolidationConfig):
        self.config = config
        self.issues = []
    
    def validate_match(self, match: ConsolidatedMatch) -> List[str]:
        """Validate a single consolidated match and return list of issues."""
        issues = []
        
        # Check required fields
        if not match.wiki_index or match.wiki_index < 0:
            issues.append("Invalid wiki_index")
        
        if not match.brand_norm or not match.device_norm:
            issues.append("Missing brand_norm or device_norm")
        
        # Check confidence ranges
        if match.final_confidence < 0 or match.final_confidence > 1:
            issues.append(f"Invalid final_confidence: {match.final_confidence}")
        
        # Check source consistency
        if match.final_source == AnnotationSource.MANUAL_REVIEW and not match.manual_fcc_id:
            issues.append("Manual source but no manual_fcc_id")
        
        # Check conflict flags consistency
        if match.conflict_detected and not match.conflict_resolution_method:
            issues.append("Conflict detected but no resolution method")
        
        # Check ground truth consistency
        if match.known_fcc_id and match.final_fcc_id:
            if match.known_fcc_id == match.final_fcc_id and match.final_confidence < self.config.min_confidence_threshold:
                issues.append("Ground truth match but low confidence")
        
        return issues
    
    def validate_dataset(self, matches: List[ConsolidatedMatch]) -> Dict[str, Any]:
        """Validate entire dataset and return comprehensive report."""
        all_issues = []
        wiki_indices = set()
        duplicate_indices = []
        
        for i, match in enumerate(matches):
            # Check for duplicates
            if match.wiki_index in wiki_indices:
                duplicate_indices.append(match.wiki_index)
            wiki_indices.add(match.wiki_index)
            
            # Validate individual match
            match_issues = self.validate_match(match)
            for issue in match_issues:
                all_issues.append(f"Row {i}, wiki_index {match.wiki_index}: {issue}")
        
        return {
            'total_matches': len(matches),
            'total_issues': len(all_issues),
            'duplicate_indices': duplicate_indices,
            'issues': all_issues,
            'validation_passed': len(all_issues) == 0 and len(duplicate_indices) == 0
        }


class ConsolidationEngine:
    """Main engine for consolidating automated and manual results."""
    
    def __init__(self, config: ConsolidationConfig = None):
        self.config = config or ConsolidationConfig()
        self.metrics = ConsolidationMetrics()
        self.validator = DataQualityValidator(self.config)
        self.audit_log = []
        
        # Create output directory
        self.output_dir = Path("consolidation_output")
        self.output_dir.mkdir(exist_ok=True)
        
        logger.info(f"Initialized ConsolidationEngine with strategy: {self.config.conflict_resolution_strategy}")
    
    def load_automated_results(self, 
                             ensemble_file: Optional[str] = None,
                             hybrid_file: Optional[str] = None,
                             faiss_file: Optional[str] = None) -> pd.DataFrame:
        """Load automated results from various sources."""
        # This would load from the complete automated results
        # For now, return a placeholder structure
        logger.info("Loading automated results...")
        
        # In real implementation, this would load actual files
        # For demonstration, return structure based on existing analysis files
        automated_df = pd.DataFrame()
        
        # Load from analysis data if available
        analysis_files = [
            "analysis_data/ground_truth_validation.csv",
            "analysis_data/stratified_sample.csv", 
            "analysis_data/method_disagreements.csv"
        ]
        
        dfs = []
        for file_path in analysis_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                dfs.append(df)
        
        if dfs:
            automated_df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=['wiki_index'])
        
        logger.info(f"Loaded {len(automated_df)} automated results")
        return automated_df
    
    def load_manual_annotations(self, 
                              disagreements_file: str = "manual_review_disagreements.csv",
                              validation_file: str = "manual_review_validation.csv",
                              failures_file: str = "manual_review_failures.csv") -> pd.DataFrame:
        """Load manual annotations from review sessions."""
        logger.info("Loading manual annotations...")
        
        manual_dfs = []
        
        # Load different types of manual reviews
        review_files = [
            (disagreements_file, "disagreements"),
            (validation_file, "validation"), 
            (failures_file, "failures")
        ]
        
        for file_path, review_type in review_files:
            if os.path.exists(file_path):
                df = pd.read_csv(file_path)
                df['review_type'] = review_type
                manual_dfs.append(df)
                logger.info(f"Loaded {len(df)} manual annotations from {review_type}")
        
        if manual_dfs:
            manual_df = pd.concat(manual_dfs, ignore_index=True)
            # Remove duplicates, keeping the most recent review
            manual_df = manual_df.drop_duplicates(subset=['wiki_index'], keep='last')
        else:
            manual_df = pd.DataFrame()
        
        logger.info(f"Total manual annotations loaded: {len(manual_df)}")
        return manual_df
    
    def detect_conflicts(self, automated_row: pd.Series, manual_row: pd.Series) -> Tuple[bool, str]:
        """Detect conflicts between automated and manual results."""
        conflicts = []
        
        # Get the recommended FCC IDs from each source
        auto_fcc = automated_row.get('ensemble_top_fcc') or automated_row.get('hybrid_top_fcc')
        manual_fcc = manual_row.get('manual_fcc_id') or manual_row.get('ensemble_top_fcc')
        
        # Check if they disagree on the FCC ID
        if pd.notna(auto_fcc) and pd.notna(manual_fcc) and auto_fcc != manual_fcc:
            conflicts.append("fcc_id_mismatch")
        
        # Check manual correctness flag
        if manual_row.get('manual_is_correct') == False:
            conflicts.append("manual_marked_incorrect")
        
        # Check if manual reviewer provided a different best method
        manual_best = manual_row.get('manual_best_method')
        if pd.notna(manual_best) and manual_best != 'ensemble':
            conflicts.append("method_preference_conflict")
        
        has_conflict = len(conflicts) > 0
        conflict_description = "; ".join(conflicts) if conflicts else ""
        
        return has_conflict, conflict_description
    
    def resolve_conflict(self, automated_row: pd.Series, manual_row: pd.Series, 
                        conflict_description: str) -> Tuple[str, float, AnnotationSource, str]:
        """Resolve conflicts based on configured strategy."""
        strategy = self.config.conflict_resolution_strategy
        
        # Extract relevant values
        auto_fcc = automated_row.get('ensemble_top_fcc') or automated_row.get('hybrid_top_fcc')
        auto_confidence = automated_row.get('ensemble_top_score', 0.0)
        
        manual_fcc = manual_row.get('manual_fcc_id') or manual_row.get('ensemble_top_fcc')
        manual_confidence = manual_row.get('manual_confidence', 1.0)  # Assume high confidence for manual
        manual_is_correct = manual_row.get('manual_is_correct')
        reviewer = manual_row.get('reviewer_initials', 'unknown')
        
        if strategy == ConflictResolutionStrategy.MANUAL_PRIORITY:
            # Manual always wins
            final_fcc = manual_fcc if pd.notna(manual_fcc) else auto_fcc
            final_confidence = manual_confidence if pd.notna(manual_confidence) else auto_confidence
            final_source = AnnotationSource.MANUAL_REVIEW
            rationale = "Manual annotation prioritized over automated result"
            
        elif strategy == ConflictResolutionStrategy.CONFIDENCE_BASED:
            # Higher confidence wins
            if manual_confidence > auto_confidence:
                final_fcc = manual_fcc
                final_confidence = manual_confidence
                final_source = AnnotationSource.MANUAL_REVIEW
                rationale = f"Manual confidence ({manual_confidence:.3f}) > automated ({auto_confidence:.3f})"
            else:
                final_fcc = auto_fcc
                final_confidence = auto_confidence
                final_source = AnnotationSource.AUTOMATED_ENSEMBLE
                rationale = f"Automated confidence ({auto_confidence:.3f}) >= manual ({manual_confidence:.3f})"
                
        elif strategy == ConflictResolutionStrategy.REVIEWER_PRIORITY:
            # Trusted reviewers take priority
            if reviewer in self.config.trusted_reviewers:
                final_fcc = manual_fcc
                final_confidence = manual_confidence
                final_source = AnnotationSource.MANUAL_REVIEW
                rationale = f"Trusted reviewer {reviewer} annotation"
            else:
                final_fcc = auto_fcc
                final_confidence = auto_confidence
                final_source = AnnotationSource.AUTOMATED_ENSEMBLE
                rationale = f"Non-trusted reviewer {reviewer}, using automated result"
                
        else:  # HYBRID strategy
            # Combine multiple factors
            manual_weight = 0.7  # Base weight for manual
            
            # Adjust based on reviewer trust
            if reviewer in self.config.trusted_reviewers:
                manual_weight += 0.2
            
            # Adjust based on manual correctness flag
            if manual_is_correct == True:
                manual_weight += 0.1
            elif manual_is_correct == False:
                manual_weight -= 0.3
            
            # Adjust based on confidence difference
            conf_diff = manual_confidence - auto_confidence
            manual_weight += conf_diff * 0.2
            
            # Clamp weight
            manual_weight = max(0.0, min(1.0, manual_weight))
            
            if manual_weight > 0.5:
                final_fcc = manual_fcc
                final_confidence = manual_confidence
                final_source = AnnotationSource.MANUAL_REVIEW
                rationale = f"Hybrid decision favored manual (weight: {manual_weight:.3f})"
            else:
                final_fcc = auto_fcc
                final_confidence = auto_confidence
                final_source = AnnotationSource.AUTOMATED_ENSEMBLE
                rationale = f"Hybrid decision favored automated (manual weight: {manual_weight:.3f})"
        
        return final_fcc, final_confidence, final_source, rationale
    
    def consolidate_single_entry(self, wiki_index: int, 
                               automated_row: Optional[pd.Series] = None,
                               manual_row: Optional[pd.Series] = None) -> ConsolidatedMatch:
        """Consolidate a single wiki entry from automated and manual sources."""
        
        # Extract basic info (prefer manual if available, then automated)
        if manual_row is not None:
            brand_norm = manual_row.get('brand_norm', '')
            device_norm = manual_row.get('device_norm', '')
            year = manual_row.get('year')
            known_fcc_id = manual_row.get('known_fcc_id')
        elif automated_row is not None:
            brand_norm = automated_row.get('brand_norm', '')
            device_norm = automated_row.get('device_norm', '')
            year = automated_row.get('year')
            known_fcc_id = automated_row.get('known_fcc_id')
        else:
            raise ValueError(f"No data available for wiki_index {wiki_index}")
        
        # Extract automated results
        ensemble_fcc_id = automated_row.get('ensemble_top_fcc') if automated_row is not None else None
        ensemble_confidence = automated_row.get('ensemble_top_score', 0.0) if automated_row is not None else 0.0
        hybrid_fcc_id = automated_row.get('hybrid_top_fcc') if automated_row is not None else None
        hybrid_confidence = automated_row.get('hybrid_top_score', 0.0) if automated_row is not None else 0.0
        faiss_fcc_id = automated_row.get('faiss_top_fcc') if automated_row is not None else None
        faiss_confidence = automated_row.get('faiss_top_score', 0.0) if automated_row is not None else 0.0
        
        # Extract manual results
        manual_fcc_id = manual_row.get('manual_fcc_id') if manual_row is not None else None
        manual_confidence = manual_row.get('manual_confidence') if manual_row is not None else None
        manual_is_correct = manual_row.get('manual_is_correct') if manual_row is not None else None
        manual_notes = manual_row.get('manual_notes') if manual_row is not None else None
        reviewer_initials = manual_row.get('reviewer_initials') if manual_row is not None else None
        
        # Detect conflicts
        conflict_detected = False
        conflict_resolution_method = None
        decision_rationale = ""
        
        if automated_row is not None and manual_row is not None:
            conflict_detected, conflict_description = self.detect_conflicts(automated_row, manual_row)
            
            if conflict_detected:
                final_fcc_id, final_confidence, final_source, decision_rationale = \
                    self.resolve_conflict(automated_row, manual_row, conflict_description)
                conflict_resolution_method = self.config.conflict_resolution_strategy.value
            else:
                # No conflict - prefer manual if available
                final_fcc_id = manual_fcc_id if pd.notna(manual_fcc_id) else ensemble_fcc_id
                final_confidence = manual_confidence if pd.notna(manual_confidence) else ensemble_confidence
                final_source = AnnotationSource.MANUAL_REVIEW if pd.notna(manual_fcc_id) else AnnotationSource.AUTOMATED_ENSEMBLE
                decision_rationale = "No conflict detected, using available annotation"
                
        elif manual_row is not None:
            # Manual only
            final_fcc_id = manual_fcc_id
            final_confidence = manual_confidence or 0.5
            final_source = AnnotationSource.MANUAL_REVIEW
            decision_rationale = "Manual annotation only"
            
        else:
            # Automated only
            final_fcc_id = ensemble_fcc_id
            final_confidence = ensemble_confidence
            final_source = AnnotationSource.AUTOMATED_ENSEMBLE
            decision_rationale = "Automated result only"
        
        # Calculate method agreement score
        method_scores = [s for s in [ensemble_confidence, hybrid_confidence, faiss_confidence] if s > 0]
        method_agreement_score = 1.0 - np.std(method_scores) if len(method_scores) > 1 else 1.0
        confidence_variance = np.var(method_scores) if len(method_scores) > 1 else 0.0
        
        # Create consolidated match
        match = ConsolidatedMatch(
            wiki_index=wiki_index,
            brand_norm=brand_norm,
            device_norm=device_norm,
            year=year,
            
            final_fcc_id=final_fcc_id,
            final_confidence=final_confidence or 0.0,
            final_source=final_source,
            
            ensemble_fcc_id=ensemble_fcc_id,
            ensemble_confidence=ensemble_confidence,
            hybrid_fcc_id=hybrid_fcc_id,
            hybrid_confidence=hybrid_confidence,
            faiss_fcc_id=faiss_fcc_id,
            faiss_confidence=faiss_confidence,
            
            manual_fcc_id=manual_fcc_id,
            manual_confidence=manual_confidence,
            manual_is_correct=manual_is_correct,
            manual_notes=manual_notes,
            reviewer_initials=reviewer_initials,
            
            known_fcc_id=known_fcc_id,
            
            decision_timestamp=datetime.now(),
            decision_rationale=decision_rationale,
            conflict_detected=conflict_detected,
            conflict_resolution_method=conflict_resolution_method,
            
            method_agreement_score=method_agreement_score,
            confidence_variance=confidence_variance
        )
        
        # Update metrics
        self.metrics.update(match)
        
        return match
    
    def consolidate_final_results(self, 
                                automated_results_file: Optional[str] = None,
                                manual_annotations_dir: str = ".",
                                output_prefix: str = "consolidated_results") -> Dict[str, Any]:
        """
        Main function to consolidate all automated and manual results.
        
        Args:
            automated_results_file: Path to complete automated results (if available)
            manual_annotations_dir: Directory containing manual annotation files
            output_prefix: Prefix for output files
            
        Returns:
            Dictionary with consolidation summary and file paths
        """
        logger.info("Starting final results consolidation...")
        
        # Load data
        automated_df = self.load_automated_results()
        manual_df = self.load_manual_annotations(
            disagreements_file=os.path.join(manual_annotations_dir, "manual_review_disagreements.csv"),
            validation_file=os.path.join(manual_annotations_dir, "manual_review_validation.csv"),
            failures_file=os.path.join(manual_annotations_dir, "manual_review_failures.csv")
        )
        
        # Get all unique wiki indices
        all_indices = set()
        if not automated_df.empty:
            all_indices.update(automated_df['wiki_index'].unique())
        if not manual_df.empty:
            all_indices.update(manual_df['wiki_index'].unique())
        
        if not all_indices:
            raise ValueError("No data found in either automated or manual results")
        
        logger.info(f"Consolidating results for {len(all_indices)} wiki entries")
        
        # Create index lookups for efficiency
        automated_lookup = automated_df.set_index('wiki_index') if not automated_df.empty else pd.DataFrame()
        manual_lookup = manual_df.set_index('wiki_index') if not manual_df.empty else pd.DataFrame()
        
        # Consolidate each entry
        consolidated_matches = []
        
        for wiki_index in sorted(all_indices):
            automated_row = automated_lookup.loc[wiki_index] if wiki_index in automated_lookup.index else None
            manual_row = manual_lookup.loc[wiki_index] if wiki_index in manual_lookup.index else None
            
            try:
                match = self.consolidate_single_entry(wiki_index, automated_row, manual_row)
                consolidated_matches.append(match)
                
                if len(consolidated_matches) % 100 == 0:
                    logger.info(f"Processed {len(consolidated_matches)} entries...")
                    
            except Exception as e:
                logger.error(f"Error consolidating wiki_index {wiki_index}: {e}")
                continue
        
        logger.info(f"Consolidated {len(consolidated_matches)} total entries")
        
        # Validate results
        validation_report = self.validator.validate_dataset(consolidated_matches)
        
        # Generate metrics report
        metrics_report = self.metrics.generate_report()
        
        # Export results in multiple formats
        output_files = self._export_results(consolidated_matches, output_prefix)
        
        # Generate final summary
        summary = {
            'consolidation_timestamp': datetime.now().isoformat(),
            'total_entries_processed': len(consolidated_matches),
            'automated_entries': len(automated_df) if not automated_df.empty else 0,
            'manual_entries': len(manual_df) if not manual_df.empty else 0,
            'conflicts_detected': self.metrics.conflicts_detected,
            'conflicts_resolved': self.metrics.conflicts_resolved,
            'validation_passed': validation_report['validation_passed'],
            'output_files': output_files,
            'metrics': metrics_report,
            'validation_report': validation_report,
            'config': asdict(self.config)
        }
        
        # Save summary
        summary_file = self.output_dir / f"{output_prefix}_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Consolidation complete. Summary saved to {summary_file}")
        
        return summary
    
    def _export_results(self, matches: List[ConsolidatedMatch], prefix: str) -> Dict[str, str]:
        """Export consolidated results in multiple formats."""
        output_files = {}
        
        # Convert to DataFrame for easier export
        df_data = []
        for match in matches:
            row = asdict(match)
            # Convert enums to strings
            row['final_source'] = row['final_source'].value if row['final_source'] else None
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        
        # Export in requested formats
        for format_type in self.config.output_formats:
            if format_type == 'csv':
                file_path = self.output_dir / f"{prefix}.csv"
                df.to_csv(file_path, index=False)
                output_files['csv'] = str(file_path)
                
            elif format_type == 'json':
                file_path = self.output_dir / f"{prefix}.json"
                df.to_json(file_path, orient='records', indent=2, date_format='iso')
                output_files['json'] = str(file_path)
                
            elif format_type == 'parquet':
                file_path = self.output_dir / f"{prefix}.parquet"
                df.to_parquet(file_path, index=False)
                output_files['parquet'] = str(file_path)
        
        # Also export a production-ready version with minimal columns
        production_df = df[[
            'wiki_index', 'brand_norm', 'device_norm', 'year',
            'final_fcc_id', 'final_confidence', 'final_source',
            'decision_timestamp', 'decision_rationale'
        ]].copy()
        
        production_file = self.output_dir / f"{prefix}_production.csv"
        production_df.to_csv(production_file, index=False)
        output_files['production_csv'] = str(production_file)
        
        return output_files
    
    def update_with_new_annotations(self, new_manual_file: str, 
                                  existing_results_file: str,
                                  output_prefix: str = "updated_consolidated") -> Dict[str, Any]:
        """
        Update existing consolidated results with new manual annotations.
        Supports incremental updates as more annotations become available.
        """
        logger.info(f"Updating consolidated results with new annotations from {new_manual_file}")
        
        # Load existing consolidated results
        existing_df = pd.read_csv(existing_results_file)
        existing_matches = []
        
        for _, row in existing_df.iterrows():
            # Reconstruct ConsolidatedMatch objects
            match = ConsolidatedMatch(
                wiki_index=int(row['wiki_index']),
                brand_norm=row['brand_norm'],
                device_norm=row['device_norm'],
                year=row.get('year'),
                final_fcc_id=row.get('final_fcc_id'),
                final_confidence=float(row.get('final_confidence', 0)),
                final_source=AnnotationSource(row['final_source']),
                ensemble_fcc_id=row.get('ensemble_fcc_id'),
                ensemble_confidence=float(row.get('ensemble_confidence', 0)),
                hybrid_fcc_id=row.get('hybrid_fcc_id'),
                hybrid_confidence=float(row.get('hybrid_confidence', 0)),
                faiss_fcc_id=row.get('faiss_fcc_id'),
                faiss_confidence=float(row.get('faiss_confidence', 0)),
                manual_fcc_id=row.get('manual_fcc_id'),
                manual_confidence=row.get('manual_confidence'),
                manual_is_correct=row.get('manual_is_correct'),
                manual_notes=row.get('manual_notes'),
                reviewer_initials=row.get('reviewer_initials'),
                known_fcc_id=row.get('known_fcc_id'),
                decision_timestamp=datetime.fromisoformat(row['decision_timestamp']),
                decision_rationale=row['decision_rationale'],
                conflict_detected=bool(row.get('conflict_detected', False)),
                conflict_resolution_method=row.get('conflict_resolution_method'),
                method_agreement_score=float(row.get('method_agreement_score', 1.0)),
                confidence_variance=float(row.get('confidence_variance', 0.0)),
                version=int(row.get('version', 1))
            )
            existing_matches.append(match)
        
        # Load new manual annotations
        new_manual_df = pd.read_csv(new_manual_file)
        
        # Update existing matches with new annotations
        updated_matches = []
        updated_count = 0
        
        for match in existing_matches:
            # Check if there's a new annotation for this wiki_index
            new_annotation = new_manual_df[new_manual_df['wiki_index'] == match.wiki_index]
            
            if not new_annotation.empty:
                # Update with new annotation
                new_row = new_annotation.iloc[0]
                
                # Create automated row from existing match
                automated_data = {
                    'wiki_index': match.wiki_index,
                    'brand_norm': match.brand_norm,
                    'device_norm': match.device_norm,
                    'year': match.year,
                    'known_fcc_id': match.known_fcc_id,
                    'ensemble_top_fcc': match.ensemble_fcc_id,
                    'ensemble_top_score': match.ensemble_confidence,
                    'hybrid_top_fcc': match.hybrid_fcc_id,
                    'hybrid_top_score': match.hybrid_confidence,
                    'faiss_top_fcc': match.faiss_fcc_id,
                    'faiss_top_score': match.faiss_confidence
                }
                automated_row = pd.Series(automated_data)
                
                # Re-consolidate with new manual annotation
                updated_match = self.consolidate_single_entry(
                    match.wiki_index, automated_row, new_row
                )
                updated_match.version = match.version + 1
                updated_match.last_updated = datetime.now()
                
                updated_matches.append(updated_match)
                updated_count += 1
            else:
                # No new annotation, keep existing
                updated_matches.append(match)
        
        logger.info(f"Updated {updated_count} entries with new annotations")
        
        # Export updated results
        output_files = self._export_results(updated_matches, output_prefix)
        
        # Generate update summary
        update_summary = {
            'update_timestamp': datetime.now().isoformat(),
            'total_entries': len(updated_matches),
            'entries_updated': updated_count,
            'new_annotations_file': new_manual_file,
            'existing_results_file': existing_results_file,
            'output_files': output_files,
            'metrics': self.metrics.generate_report()
        }
        
        # Save update summary
        summary_file = self.output_dir / f"{output_prefix}_update_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(update_summary, f, indent=2, default=str)
        
        return update_summary


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_production_consolidation(
    conflict_strategy: str = "manual_priority",
    output_formats: List[str] = None,
    trusted_reviewers: List[str] = None
) -> ConsolidationEngine:
    """Create a production-ready consolidation engine with sensible defaults."""
    
    if output_formats is None:
        output_formats = ['csv', 'json', 'parquet']
    
    if trusted_reviewers is None:
        trusted_reviewers = ['expert1', 'expert2']  # Configure based on actual reviewers
    
    config = ConsolidationConfig(
        conflict_resolution_strategy=ConflictResolutionStrategy(conflict_strategy),
        min_confidence_threshold=0.5,
        high_confidence_threshold=0.8,
        trusted_reviewers=trusted_reviewers,
        output_formats=output_formats,
        audit_trail_enabled=True,
        version_control_enabled=True,
        backup_original_data=True
    )
    
    return ConsolidationEngine(config)


def quick_consolidation(output_prefix: str = "quick_consolidated") -> Dict[str, Any]:
    """Perform a quick consolidation with default settings."""
    engine = create_production_consolidation()
    return engine.consolidate_final_results(output_prefix=output_prefix)


if __name__ == "__main__":
    # Example usage
    print("Router Matching Results Consolidation System")
    print("=" * 50)
    
    # Create consolidation engine
    engine = create_production_consolidation(
        conflict_strategy="manual_priority",
        trusted_reviewers=["reviewer1", "expert_annotator"]
    )
    
    # Run consolidation
    try:
        summary = engine.consolidate_final_results(
            output_prefix="final_consolidated_results"
        )
        
        print(f"Consolidation completed successfully!")
        print(f"Total entries processed: {summary['total_entries_processed']}")
        print(f"Conflicts detected: {summary['conflicts_detected']}")
        print(f"Conflicts resolved: {summary['conflicts_resolved']}")
        print(f"Output files: {list(summary['output_files'].keys())}")
        
    except Exception as e:
        print(f"Consolidation failed: {e}")
        logger.error(f"Consolidation error: {e}", exc_info=True)