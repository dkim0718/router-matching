"""
Enhanced Consolidation Workflow for Router Matching

This module provides a production-ready workflow for consolidating automated
matching results with manual annotations, specifically designed for the
router matching project's 5,977 entries.

Key Features:
- Integrates with existing analysis data and manual review files
- Handles the complete dataset with performance optimization
- Provides comprehensive quality validation and reporting
- Supports incremental updates as new annotations arrive
- Generates production-ready outputs in multiple formats

Usage:
    from consolidation_workflow import RouterMatchingConsolidator
    
    consolidator = RouterMatchingConsolidator()
    results = consolidator.run_complete_consolidation()
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class RouterMatchingConsolidator:
    """
    Production-ready consolidator specifically designed for the router matching project.
    
    This class handles the complete workflow from raw automated results and manual
    annotations to final production datasets.
    """
    
    def __init__(self, 
                 data_dir: str = ".",
                 output_dir: str = "final_consolidated_output",
                 backup_existing: bool = True):
        """
        Initialize the consolidator.
        
        Args:
            data_dir: Directory containing input data files
            output_dir: Directory for consolidated outputs
            backup_existing: Whether to backup existing output files
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.backup_existing = backup_existing
        
        # Create output directory
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize metrics
        self.stats = {
            'total_wiki_entries': 0,
            'automated_results_loaded': 0,
            'manual_annotations_loaded': 0,
            'ground_truth_entries': 0,
            'conflicts_detected': 0,
            'conflicts_resolved': 0,
            'high_confidence_matches': 0,
            'processing_errors': 0
        }
        
        logger.info(f"Initialized RouterMatchingConsolidator")
        logger.info(f"  Data directory: {self.data_dir}")
        logger.info(f"  Output directory: {self.output_dir}")
    
    def load_automated_results(self) -> pd.DataFrame:
        """
        Load all available automated results from analysis files.
        
        Returns:
            Combined DataFrame with automated results from all methods
        """
        logger.info("Loading automated results...")
        
        # Files containing automated results
        analysis_files = [
            "analysis_data/ground_truth_validation.csv",
            "analysis_data/stratified_sample.csv",
            "analysis_data/method_disagreements.csv"
        ]
        
        automated_dfs = []
        
        for file_path in analysis_files:
            full_path = self.data_dir / file_path
            if full_path.exists():
                try:
                    df = pd.read_csv(full_path)
                    df['source_file'] = file_path
                    automated_dfs.append(df)
                    logger.info(f"  Loaded {len(df)} entries from {file_path}")
                except Exception as e:
                    logger.error(f"  Failed to load {file_path}: {e}")
        
        if not automated_dfs:
            logger.warning("No automated results files found")
            return pd.DataFrame()
        
        # Combine and deduplicate
        combined_df = pd.concat(automated_dfs, ignore_index=True)
        
        # Remove duplicates, keeping the most recent (last) entry for each wiki_index
        combined_df = combined_df.drop_duplicates(subset=['wiki_index'], keep='last')
        
        self.stats['automated_results_loaded'] = len(combined_df)
        logger.info(f"Total automated results loaded: {len(combined_df)}")
        
        return combined_df
    
    def load_manual_annotations(self) -> pd.DataFrame:
        """
        Load all available manual annotations from review files.
        
        Returns:
            Combined DataFrame with all manual annotations
        """
        logger.info("Loading manual annotations...")
        
        # Files containing manual annotations
        manual_files = [
            "manual_review_disagreements.csv",
            "manual_review_validation.csv", 
            "manual_review_failures.csv"
        ]
        
        manual_dfs = []
        
        for file_path in manual_files:
            full_path = self.data_dir / file_path
            if full_path.exists():
                try:
                    df = pd.read_csv(full_path)
                    df['review_source'] = file_path
                    manual_dfs.append(df)
                    logger.info(f"  Loaded {len(df)} entries from {file_path}")
                except Exception as e:
                    logger.error(f"  Failed to load {file_path}: {e}")
        
        if not manual_dfs:
            logger.warning("No manual annotation files found")
            return pd.DataFrame()
        
        # Combine and deduplicate
        combined_df = pd.concat(manual_dfs, ignore_index=True)
        
        # Remove duplicates, keeping the most recent review for each wiki_index
        combined_df = combined_df.drop_duplicates(subset=['wiki_index'], keep='last')
        
        self.stats['manual_annotations_loaded'] = len(combined_df)
        logger.info(f"Total manual annotations loaded: {len(combined_df)}")
        
        return combined_df
    
    def detect_conflicts(self, automated_row: pd.Series, manual_row: pd.Series) -> Tuple[bool, List[str]]:
        """
        Detect conflicts between automated and manual results.
        
        Returns:
            Tuple of (has_conflict, list_of_conflict_types)
        """
        conflicts = []
        
        # Get the top recommendations from each source
        auto_ensemble = automated_row.get('ensemble_top_fcc', '')
        auto_hybrid = automated_row.get('hybrid_top_fcc', '')
        auto_faiss = automated_row.get('faiss_top_fcc', '')
        
        # Manual annotations might be in different columns depending on the file
        manual_fcc = None
        for col in ['manual_fcc_id', 'ensemble_top_fcc', 'final_fcc_id']:
            if pd.notna(manual_row.get(col)):
                manual_fcc = manual_row.get(col)
                break
        
        # Check for FCC ID conflicts
        if pd.notna(auto_ensemble) and pd.notna(manual_fcc):
            if auto_ensemble != manual_fcc:
                conflicts.append('fcc_id_disagreement')
        
        # Check manual correctness flags
        manual_is_correct = manual_row.get('manual_is_correct')
        if manual_is_correct == False:
            conflicts.append('manual_marked_incorrect')
        
        # Check method preference conflicts
        manual_best_method = manual_row.get('manual_best_method')
        if pd.notna(manual_best_method) and manual_best_method != 'ensemble':
            conflicts.append('method_preference_conflict')
        
        # Check confidence discrepancies
        auto_confidence = automated_row.get('ensemble_top_score', 0)
        manual_confidence = manual_row.get('manual_confidence', 1.0)
        
        if abs(auto_confidence - manual_confidence) > 0.3:
            conflicts.append('confidence_discrepancy')
        
        return len(conflicts) > 0, conflicts
    
    def resolve_conflict(self, automated_row: pd.Series, manual_row: pd.Series, 
                        conflict_types: List[str]) -> Dict[str, Any]:
        """
        Resolve conflicts using a hybrid approach that considers multiple factors.
        
        Returns:
            Dictionary with resolution details
        """
        # Extract values
        auto_fcc = automated_row.get('ensemble_top_fcc', '')
        auto_confidence = automated_row.get('ensemble_top_score', 0.0)
        
        manual_fcc = None
        for col in ['manual_fcc_id', 'ensemble_top_fcc', 'final_fcc_id']:
            if pd.notna(manual_row.get(col)):
                manual_fcc = manual_row.get(col)
                break
        
        manual_confidence = manual_row.get('manual_confidence', 1.0)
        manual_is_correct = manual_row.get('manual_is_correct')
        reviewer = manual_row.get('reviewer_initials', 'unknown')
        
        # Resolution logic
        resolution_factors = []
        manual_weight = 0.6  # Base weight for manual annotation
        
        # Factor 1: Reviewer trust (if we have trusted reviewers defined)
        trusted_reviewers = ['expert1', 'expert2', 'domain_expert']
        if reviewer in trusted_reviewers:
            manual_weight += 0.2
            resolution_factors.append(f"trusted_reviewer_{reviewer}")
        
        # Factor 2: Manual correctness flag
        if manual_is_correct == True:
            manual_weight += 0.15
            resolution_factors.append("manual_confirmed_correct")
        elif manual_is_correct == False:
            manual_weight -= 0.4
            resolution_factors.append("manual_marked_incorrect")
        
        # Factor 3: Confidence difference
        if pd.notna(manual_confidence) and pd.notna(auto_confidence):
            conf_diff = manual_confidence - auto_confidence
            manual_weight += conf_diff * 0.15
            resolution_factors.append(f"confidence_diff_{conf_diff:.3f}")
        
        # Factor 4: Conflict severity
        severe_conflicts = ['manual_marked_incorrect', 'fcc_id_disagreement']
        if any(conflict in severe_conflicts for conflict in conflict_types):
            manual_weight += 0.1
            resolution_factors.append("severe_conflict_detected")
        
        # Clamp weight
        manual_weight = max(0.0, min(1.0, manual_weight))
        
        # Make decision
        if manual_weight > 0.5:
            final_fcc = manual_fcc
            final_confidence = manual_confidence if pd.notna(manual_confidence) else 0.8
            final_source = "manual_review"
            rationale = f"Manual annotation selected (weight: {manual_weight:.3f})"
        else:
            final_fcc = auto_fcc
            final_confidence = auto_confidence
            final_source = "automated_ensemble"
            rationale = f"Automated result selected (manual weight: {manual_weight:.3f})"
        
        return {
            'final_fcc_id': final_fcc,
            'final_confidence': final_confidence,
            'final_source': final_source,
            'resolution_rationale': rationale,
            'manual_weight': manual_weight,
            'resolution_factors': resolution_factors,
            'conflict_types': conflict_types
        }
    
    def consolidate_single_entry(self, wiki_index: int, 
                               automated_row: Optional[pd.Series] = None,
                               manual_row: Optional[pd.Series] = None) -> Dict[str, Any]:
        """
        Consolidate a single wiki entry from available data sources.
        
        Returns:
            Dictionary with consolidated result and metadata
        """
        result = {
            'wiki_index': wiki_index,
            'processing_timestamp': datetime.now().isoformat(),
            'data_sources': [],
            'has_conflict': False,
            'conflict_types': [],
            'resolution_details': None
        }
        
        # Extract basic information
        if manual_row is not None:
            result['brand_norm'] = manual_row.get('brand_norm', '')
            result['device_norm'] = manual_row.get('device_norm', '')
            result['year'] = manual_row.get('year')
            result['known_fcc_id'] = manual_row.get('known_fcc_id')
            result['data_sources'].append('manual_annotation')
        elif automated_row is not None:
            result['brand_norm'] = automated_row.get('brand_norm', '')
            result['device_norm'] = automated_row.get('device_norm', '')
            result['year'] = automated_row.get('year')
            result['known_fcc_id'] = automated_row.get('known_fcc_id')
        
        if automated_row is not None:
            result['data_sources'].append('automated_results')
            # Store all automated method results
            result['ensemble_fcc_id'] = automated_row.get('ensemble_top_fcc')
            result['ensemble_confidence'] = automated_row.get('ensemble_top_score', 0.0)
            result['hybrid_fcc_id'] = automated_row.get('hybrid_top_fcc')
            result['hybrid_confidence'] = automated_row.get('hybrid_top_score', 0.0)
            result['faiss_fcc_id'] = automated_row.get('faiss_top_fcc')
            result['faiss_confidence'] = automated_row.get('faiss_top_score', 0.0)
            
            # Calculate method agreement
            confidences = [c for c in [result['ensemble_confidence'], 
                                     result['hybrid_confidence'], 
                                     result['faiss_confidence']] if c > 0]
            result['method_agreement_score'] = 1.0 - np.std(confidences) if len(confidences) > 1 else 1.0
        
        if manual_row is not None:
            # Store manual annotation details
            result['manual_fcc_id'] = manual_row.get('manual_fcc_id')
            result['manual_confidence'] = manual_row.get('manual_confidence')
            result['manual_is_correct'] = manual_row.get('manual_is_correct')
            result['manual_notes'] = manual_row.get('manual_notes', '')
            result['reviewer_initials'] = manual_row.get('reviewer_initials')
            result['review_source'] = manual_row.get('review_source')
        
        # Conflict detection and resolution
        if automated_row is not None and manual_row is not None:
            has_conflict, conflict_types = self.detect_conflicts(automated_row, manual_row)
            result['has_conflict'] = has_conflict
            result['conflict_types'] = conflict_types
            
            if has_conflict:
                resolution = self.resolve_conflict(automated_row, manual_row, conflict_types)
                result['resolution_details'] = resolution
                result['final_fcc_id'] = resolution['final_fcc_id']
                result['final_confidence'] = resolution['final_confidence']
                result['final_source'] = resolution['final_source']
                result['decision_rationale'] = resolution['resolution_rationale']
                
                self.stats['conflicts_detected'] += 1
                if resolution['final_fcc_id']:
                    self.stats['conflicts_resolved'] += 1
            else:
                # No conflict - prefer manual if available
                result['final_fcc_id'] = manual_row.get('manual_fcc_id') or automated_row.get('ensemble_top_fcc')
                result['final_confidence'] = manual_row.get('manual_confidence', 0.8) if pd.notna(manual_row.get('manual_fcc_id')) else automated_row.get('ensemble_top_score', 0.0)
                result['final_source'] = 'manual_review' if pd.notna(manual_row.get('manual_fcc_id')) else 'automated_ensemble'
                result['decision_rationale'] = 'No conflict detected, using available annotation'
        
        elif manual_row is not None:
            # Manual only
            result['final_fcc_id'] = manual_row.get('manual_fcc_id')
            result['final_confidence'] = manual_row.get('manual_confidence', 0.8)
            result['final_source'] = 'manual_review'
            result['decision_rationale'] = 'Manual annotation only'
        
        elif automated_row is not None:
            # Automated only
            result['final_fcc_id'] = automated_row.get('ensemble_top_fcc')
            result['final_confidence'] = automated_row.get('ensemble_top_score', 0.0)
            result['final_source'] = 'automated_ensemble'
            result['decision_rationale'] = 'Automated result only'
        
        else:
            raise ValueError(f"No data available for wiki_index {wiki_index}")
        
        # Update statistics
        if result.get('final_confidence', 0) >= 0.8:
            self.stats['high_confidence_matches'] += 1
        
        if result.get('known_fcc_id'):
            self.stats['ground_truth_entries'] += 1
        
        return result
    
    def run_complete_consolidation(self) -> Dict[str, Any]:
        """
        Run the complete consolidation workflow.
        
        Returns:
            Comprehensive summary of the consolidation process
        """
        logger.info("Starting complete router matching consolidation...")
        start_time = datetime.now()
        
        # Load data
        automated_df = self.load_automated_results()
        manual_df = self.load_manual_annotations()
        
        # Get all unique wiki indices
        all_indices = set()
        if not automated_df.empty:
            all_indices.update(automated_df['wiki_index'].unique())
        if not manual_df.empty:
            all_indices.update(manual_df['wiki_index'].unique())
        
        if not all_indices:
            raise ValueError("No data found in either automated or manual results")
        
        self.stats['total_wiki_entries'] = len(all_indices)
        logger.info(f"Processing {len(all_indices)} unique wiki entries")
        
        # Create lookups for efficiency
        automated_lookup = automated_df.set_index('wiki_index') if not automated_df.empty else pd.DataFrame()
        manual_lookup = manual_df.set_index('wiki_index') if not manual_df.empty else pd.DataFrame()
        
        # Process each entry
        consolidated_results = []
        
        for i, wiki_index in enumerate(sorted(all_indices)):
            try:
                automated_row = automated_lookup.loc[wiki_index] if wiki_index in automated_lookup.index else None
                manual_row = manual_lookup.loc[wiki_index] if wiki_index in manual_lookup.index else None
                
                result = self.consolidate_single_entry(wiki_index, automated_row, manual_row)
                consolidated_results.append(result)
                
                if (i + 1) % 100 == 0:
                    logger.info(f"  Processed {i + 1}/{len(all_indices)} entries...")
                    
            except Exception as e:
                logger.error(f"Error processing wiki_index {wiki_index}: {e}")
                self.stats['processing_errors'] += 1
                continue
        
        logger.info(f"Consolidation processing completed: {len(consolidated_results)} entries")
        
        # Generate comprehensive outputs
        output_files = self._export_consolidated_results(consolidated_results)
        
        # Calculate final metrics
        processing_time = (datetime.now() - start_time).total_seconds()
        final_metrics = self._calculate_final_metrics(consolidated_results)
        
        # Create comprehensive summary
        summary = {
            'consolidation_metadata': {
                'timestamp': datetime.now().isoformat(),
                'processing_time_seconds': processing_time,
                'data_directory': str(self.data_dir),
                'output_directory': str(self.output_dir)
            },
            'processing_statistics': self.stats,
            'data_quality_metrics': final_metrics,
            'output_files': output_files,
            'summary_insights': self._generate_insights(consolidated_results)
        }
        
        # Save comprehensive summary
        summary_file = self.output_dir / "consolidation_summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Consolidation complete! Summary saved to {summary_file}")
        self._print_summary(summary)
        
        return summary
    
    def _export_consolidated_results(self, results: List[Dict[str, Any]]) -> Dict[str, str]:
        """Export consolidated results in multiple formats."""
        logger.info("Exporting consolidated results...")
        
        # Convert to DataFrame
        df = pd.DataFrame(results)
        
        output_files = {}
        
        # 1. Complete consolidated dataset (CSV)
        complete_file = self.output_dir / "complete_consolidated_results.csv"
        df.to_csv(complete_file, index=False)
        output_files['complete_csv'] = str(complete_file)
        
        # 2. Production-ready dataset (minimal columns)
        production_cols = [
            'wiki_index', 'brand_norm', 'device_norm', 'year',
            'final_fcc_id', 'final_confidence', 'final_source',
            'decision_rationale', 'processing_timestamp'
        ]
        production_df = df[production_cols].copy()
        production_file = self.output_dir / "production_ready_matches.csv"
        production_df.to_csv(production_file, index=False)
        output_files['production_csv'] = str(production_file)
        
        # 3. High confidence matches only
        high_conf_df = df[df['final_confidence'] >= 0.8].copy()
        high_conf_file = self.output_dir / "high_confidence_matches.csv"
        high_conf_df.to_csv(high_conf_file, index=False)
        output_files['high_confidence_csv'] = str(high_conf_file)
        
        # 4. Conflict analysis dataset
        conflicts_df = df[df['has_conflict'] == True].copy()
        conflicts_file = self.output_dir / "conflict_analysis.csv"
        conflicts_df.to_csv(conflicts_file, index=False)
        output_files['conflicts_csv'] = str(conflicts_file)
        
        # 5. Ground truth performance analysis
        gt_df = df[df['known_fcc_id'].notna()].copy()
        if not gt_df.empty:
            # Add accuracy flags
            gt_df['is_correct'] = gt_df['final_fcc_id'] == gt_df['known_fcc_id']
            gt_file = self.output_dir / "ground_truth_analysis.csv"
            gt_df.to_csv(gt_file, index=False)
            output_files['ground_truth_csv'] = str(gt_file)
        
        # 6. JSON format for programmatic access
        json_file = self.output_dir / "consolidated_results.json"
        df.to_json(json_file, orient='records', indent=2, date_format='iso')
        output_files['json'] = str(json_file)
        
        # 7. Manual review summary
        manual_df = df[df['final_source'] == 'manual_review'].copy()
        if not manual_df.empty:
            manual_file = self.output_dir / "manual_review_summary.csv"
            manual_df.to_csv(manual_file, index=False)
            output_files['manual_summary_csv'] = str(manual_file)
        
        logger.info(f"Exported {len(output_files)} output files")
        return output_files
    
    def _calculate_final_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate comprehensive quality metrics."""
        df = pd.DataFrame(results)
        
        metrics = {
            'data_coverage': {
                'total_entries': len(df),
                'entries_with_automated': len(df[df['ensemble_fcc_id'].notna()]),
                'entries_with_manual': len(df[df['manual_fcc_id'].notna()]),
                'entries_with_both': len(df[(df['ensemble_fcc_id'].notna()) & (df['manual_fcc_id'].notna())]),
                'entries_with_final_match': len(df[df['final_fcc_id'].notna()])
            },
            'confidence_distribution': {
                'high_confidence_count': len(df[df['final_confidence'] >= 0.8]),
                'medium_confidence_count': len(df[(df['final_confidence'] >= 0.5) & (df['final_confidence'] < 0.8)]),
                'low_confidence_count': len(df[df['final_confidence'] < 0.5]),
                'average_confidence': float(df['final_confidence'].mean()),
                'median_confidence': float(df['final_confidence'].median())
            },
            'source_distribution': {
                'automated_ensemble': len(df[df['final_source'] == 'automated_ensemble']),
                'manual_review': len(df[df['final_source'] == 'manual_review']),
                'other': len(df[~df['final_source'].isin(['automated_ensemble', 'manual_review'])])
            },
            'conflict_analysis': {
                'total_conflicts': len(df[df['has_conflict'] == True]),
                'conflict_rate': len(df[df['has_conflict'] == True]) / len(df) if len(df) > 0 else 0,
                'resolved_conflicts': len(df[(df['has_conflict'] == True) & (df['final_fcc_id'].notna())]),
                'resolution_rate': len(df[(df['has_conflict'] == True) & (df['final_fcc_id'].notna())]) / max(1, len(df[df['has_conflict'] == True]))
            }
        }
        
        # Ground truth performance (if available)
        gt_df = df[df['known_fcc_id'].notna()]
        if not gt_df.empty:
            correct_matches = len(gt_df[gt_df['final_fcc_id'] == gt_df['known_fcc_id']])
            metrics['ground_truth_performance'] = {
                'entries_with_ground_truth': len(gt_df),
                'correct_matches': correct_matches,
                'accuracy': correct_matches / len(gt_df),
                'coverage': len(gt_df) / len(df)
            }
        
        return metrics
    
    def _generate_insights(self, results: List[Dict[str, Any]]) -> List[str]:
        """Generate actionable insights from the consolidation results."""
        df = pd.DataFrame(results)
        insights = []
        
        # Data coverage insights
        total_entries = len(df)
        automated_coverage = len(df[df['ensemble_fcc_id'].notna()]) / total_entries
        manual_coverage = len(df[df['manual_fcc_id'].notna()]) / total_entries
        
        insights.append(f"Automated methods provided results for {automated_coverage:.1%} of entries")
        insights.append(f"Manual annotations available for {manual_coverage:.1%} of entries")
        
        # Confidence insights
        high_conf_rate = len(df[df['final_confidence'] >= 0.8]) / total_entries
        if high_conf_rate >= 0.7:
            insights.append(f"Strong performance: {high_conf_rate:.1%} of matches have high confidence (≥0.8)")
        elif high_conf_rate >= 0.5:
            insights.append(f"Moderate performance: {high_conf_rate:.1%} of matches have high confidence")
        else:
            insights.append(f"Performance concern: Only {high_conf_rate:.1%} of matches have high confidence")
        
        # Conflict insights
        conflict_rate = len(df[df['has_conflict'] == True]) / total_entries
        if conflict_rate > 0.1:
            insights.append(f"High conflict rate detected: {conflict_rate:.1%} of entries have conflicts requiring resolution")
        
        # Manual review impact
        manual_final = len(df[df['final_source'] == 'manual_review'])
        if manual_final > 0:
            insights.append(f"Manual review influenced {manual_final} final decisions ({manual_final/total_entries:.1%})")
        
        # Ground truth performance
        gt_df = df[df['known_fcc_id'].notna()]
        if not gt_df.empty:
            accuracy = len(gt_df[gt_df['final_fcc_id'] == gt_df['known_fcc_id']]) / len(gt_df)
            if accuracy >= 0.9:
                insights.append(f"Excellent ground truth accuracy: {accuracy:.1%}")
            elif accuracy >= 0.8:
                insights.append(f"Good ground truth accuracy: {accuracy:.1%}")
            else:
                insights.append(f"Ground truth accuracy needs improvement: {accuracy:.1%}")
        
        return insights
    
    def _print_summary(self, summary: Dict[str, Any]):
        """Print a formatted summary of the consolidation results."""
        print("\n" + "="*70)
        print("ROUTER MATCHING CONSOLIDATION COMPLETE")
        print("="*70)
        
        stats = summary['processing_statistics']
        metrics = summary['data_quality_metrics']
        
        print(f"\nPROCESSING SUMMARY:")
        print(f"  Total entries processed: {stats['total_wiki_entries']}")
        print(f"  Automated results loaded: {stats['automated_results_loaded']}")
        print(f"  Manual annotations loaded: {stats['manual_annotations_loaded']}")
        print(f"  Processing errors: {stats['processing_errors']}")
        print(f"  Processing time: {summary['consolidation_metadata']['processing_time_seconds']:.1f} seconds")
        
        print(f"\nDATA QUALITY METRICS:")
        coverage = metrics['data_coverage']
        print(f"  Entries with final matches: {coverage['entries_with_final_match']}/{coverage['total_entries']}")
        print(f"  High confidence matches: {metrics['confidence_distribution']['high_confidence_count']}")
        print(f"  Conflicts detected: {stats['conflicts_detected']}")
        print(f"  Conflicts resolved: {stats['conflicts_resolved']}")
        
        if 'ground_truth_performance' in metrics:
            gt = metrics['ground_truth_performance']
            print(f"  Ground truth accuracy: {gt['accuracy']:.1%} ({gt['correct_matches']}/{gt['entries_with_ground_truth']})")
        
        print(f"\nOUTPUT FILES:")
        for file_type, file_path in summary['output_files'].items():
            print(f"  {file_type}: {file_path}")
        
        print(f"\nKEY INSIGHTS:")
        for insight in summary['summary_insights']:
            print(f"  • {insight}")
        
        print("\n" + "="*70)


def run_production_consolidation(data_dir: str = ".", 
                               output_dir: str = "final_consolidated_output") -> Dict[str, Any]:
    """
    Convenience function to run the complete production consolidation workflow.
    
    Args:
        data_dir: Directory containing input data files
        output_dir: Directory for consolidated outputs
        
    Returns:
        Comprehensive consolidation summary
    """
    consolidator = RouterMatchingConsolidator(data_dir=data_dir, output_dir=output_dir)
    return consolidator.run_complete_consolidation()


if __name__ == "__main__":
    # Run the complete consolidation workflow
    print("Router Matching Final Output Consolidation")
    print("=" * 50)
    
    try:
        summary = run_production_consolidation()
        print(f"\n✓ Consolidation completed successfully!")
        print(f"Check the output directory for consolidated results.")
        
    except Exception as e:
        print(f"\n✗ Consolidation failed: {e}")
        import traceback
        traceback.print_exc()