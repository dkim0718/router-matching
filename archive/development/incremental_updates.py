"""
Incremental Update System for Router Matching Consolidation

This module provides efficient incremental updates to consolidated results
as new manual annotations become available. It avoids full re-consolidation
and maintains version history.

Key Features:
- Efficient updates for specific entries
- Version control and change tracking
- Conflict detection for updated entries
- Batch processing for multiple updates
- Rollback capabilities
- Performance optimization for large datasets

Usage:
    from incremental_updates import IncrementalUpdater
    
    updater = IncrementalUpdater("consolidated_results.csv")
    result = updater.update_from_file("new_annotations.csv")
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set
import logging
import shutil
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class UpdateRecord:
    """Records details of an incremental update."""
    timestamp: datetime
    wiki_index: int
    previous_fcc_id: Optional[str]
    new_fcc_id: Optional[str]
    previous_confidence: float
    new_confidence: float
    previous_source: str
    new_source: str
    update_reason: str
    reviewer_initials: Optional[str]
    version_increment: int


class IncrementalUpdater:
    """
    Manages incremental updates to consolidated router matching results.
    
    This class provides efficient methods to update specific entries without
    full re-consolidation, while maintaining audit trails and version control.
    """
    
    def __init__(self, 
                 consolidated_file: str,
                 backup_dir: str = "consolidation_backups",
                 enable_versioning: bool = True):
        """
        Initialize the incremental updater.
        
        Args:
            consolidated_file: Path to existing consolidated results CSV
            backup_dir: Directory for backup files
            enable_versioning: Whether to maintain version history
        """
        self.consolidated_file = Path(consolidated_file)
        self.backup_dir = Path(backup_dir)
        self.enable_versioning = enable_versioning
        
        # Create backup directory
        self.backup_dir.mkdir(exist_ok=True)
        
        # Load existing data
        if not self.consolidated_file.exists():
            raise FileNotFoundError(f"Consolidated file not found: {consolidated_file}")
        
        self.df = pd.read_csv(self.consolidated_file)
        self.original_count = len(self.df)
        
        # Initialize update tracking
        self.update_history: List[UpdateRecord] = []
        self.current_version = self._get_current_version()
        
        logger.info(f"Initialized IncrementalUpdater for {len(self.df)} entries")
        logger.info(f"Current version: {self.current_version}")
    
    def _get_current_version(self) -> int:
        """Get current version number from existing data."""
        if 'version' in self.df.columns:
            return int(self.df['version'].max()) if not self.df['version'].isna().all() else 1
        return 1
    
    def _create_backup(self) -> str:
        """Create backup of current consolidated file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_file = self.backup_dir / f"consolidated_backup_{timestamp}_v{self.current_version}.csv"
        
        shutil.copy2(self.consolidated_file, backup_file)
        logger.info(f"Created backup: {backup_file}")
        
        return str(backup_file)
    
    def update_single_entry(self, 
                          wiki_index: int,
                          new_manual_annotation: Dict[str, Any],
                          update_reason: str = "manual_annotation_update") -> Dict[str, Any]:
        """
        Update a single entry with new manual annotation.
        
        Args:
            wiki_index: Wiki index to update
            new_manual_annotation: Dictionary with new annotation data
            update_reason: Reason for the update
            
        Returns:
            Dictionary with update result details
        """
        if wiki_index not in self.df['wiki_index'].values:
            raise ValueError(f"Wiki index {wiki_index} not found in consolidated results")
        
        # Find the row to update
        row_idx = self.df[self.df['wiki_index'] == wiki_index].index[0]
        existing_row = self.df.loc[row_idx].copy()
        
        # Store previous values for audit trail
        previous_fcc_id = existing_row.get('final_fcc_id')
        previous_confidence = existing_row.get('final_confidence', 0.0)
        previous_source = existing_row.get('final_source', '')
        
        # Apply conflict resolution logic for the update
        resolution_result = self._resolve_update_conflict(existing_row, new_manual_annotation)
        
        # Update the row
        update_data = {
            'final_fcc_id': resolution_result['final_fcc_id'],
            'final_confidence': resolution_result['final_confidence'],
            'final_source': resolution_result['final_source'],
            'decision_rationale': resolution_result['decision_rationale'],
            'manual_fcc_id': new_manual_annotation.get('manual_fcc_id'),
            'manual_confidence': new_manual_annotation.get('manual_confidence'),
            'manual_is_correct': new_manual_annotation.get('manual_is_correct'),
            'manual_notes': new_manual_annotation.get('manual_notes', ''),
            'reviewer_initials': new_manual_annotation.get('reviewer_initials'),
            'last_updated': datetime.now().isoformat(),
            'version': self.current_version + 1,
            'has_conflict': resolution_result.get('has_conflict', False),
            'conflict_types': str(resolution_result.get('conflict_types', []))
        }
        
        # Update the DataFrame
        for key, value in update_data.items():
            if key in self.df.columns:
                self.df.loc[row_idx, key] = value
        
        # Create update record
        update_record = UpdateRecord(
            timestamp=datetime.now(),
            wiki_index=wiki_index,
            previous_fcc_id=previous_fcc_id,
            new_fcc_id=resolution_result['final_fcc_id'],
            previous_confidence=previous_confidence,
            new_confidence=resolution_result['final_confidence'],
            previous_source=previous_source,
            new_source=resolution_result['final_source'],
            update_reason=update_reason,
            reviewer_initials=new_manual_annotation.get('reviewer_initials'),
            version_increment=1
        )
        
        self.update_history.append(update_record)
        
        # Prepare result
        result = {
            'wiki_index': wiki_index,
            'update_successful': True,
            'previous_values': {
                'fcc_id': previous_fcc_id,
                'confidence': previous_confidence,
                'source': previous_source
            },
            'new_values': {
                'fcc_id': resolution_result['final_fcc_id'],
                'confidence': resolution_result['final_confidence'],
                'source': resolution_result['final_source']
            },
            'resolution_details': resolution_result,
            'update_timestamp': update_record.timestamp.isoformat()
        }
        
        logger.info(f"Updated entry {wiki_index}: {previous_fcc_id} → {resolution_result['final_fcc_id']}")
        
        return result
    
    def _resolve_update_conflict(self, existing_row: pd.Series, 
                               new_annotation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Resolve conflicts for an incremental update using hybrid approach.
        
        Args:
            existing_row: Current row data
            new_annotation: New manual annotation data
            
        Returns:
            Dictionary with resolution details
        """
        # Get current automated results
        auto_fcc = existing_row.get('ensemble_fcc_id') or existing_row.get('hybrid_fcc_id')
        auto_confidence = existing_row.get('ensemble_confidence', 0.0)
        
        # Get new manual annotation
        manual_fcc = new_annotation.get('manual_fcc_id')
        manual_confidence = new_annotation.get('manual_confidence', 0.8)
        manual_is_correct = new_annotation.get('manual_is_correct')
        reviewer = new_annotation.get('reviewer_initials', 'unknown')
        
        # Detect conflicts
        conflict_types = []
        has_conflict = False
        
        if pd.notna(auto_fcc) and pd.notna(manual_fcc) and auto_fcc != manual_fcc:
            conflict_types.append('fcc_id_disagreement')
            has_conflict = True
        
        if manual_is_correct == False:
            conflict_types.append('manual_marked_incorrect')
            has_conflict = True
        
        # Resolution logic (manual priority with trust factors)
        manual_weight = 0.7  # Base weight for manual update
        
        # Trusted reviewers get higher weight
        trusted_reviewers = ['expert1', 'expert2', 'domain_specialist']
        if reviewer in trusted_reviewers:
            manual_weight += 0.2
        
        # Adjust for explicit correctness flags
        if manual_is_correct == True:
            manual_weight += 0.1
        elif manual_is_correct == False:
            manual_weight -= 0.3
        
        # Consider confidence difference
        if pd.notna(manual_confidence) and pd.notna(auto_confidence):
            conf_diff = manual_confidence - auto_confidence
            manual_weight += conf_diff * 0.1
        
        # Clamp weight
        manual_weight = max(0.0, min(1.0, manual_weight))
        
        # Make decision
        if manual_weight > 0.5:
            final_fcc = manual_fcc
            final_confidence = manual_confidence
            final_source = 'manual_review'
            rationale = f"Manual update prioritized (weight: {manual_weight:.3f})"
        else:
            final_fcc = auto_fcc
            final_confidence = auto_confidence
            final_source = 'automated_ensemble'
            rationale = f"Automated result maintained (manual weight: {manual_weight:.3f})"
        
        return {
            'final_fcc_id': final_fcc,
            'final_confidence': final_confidence,
            'final_source': final_source,
            'decision_rationale': rationale,
            'has_conflict': has_conflict,
            'conflict_types': conflict_types,
            'manual_weight': manual_weight
        }
    
    def update_from_file(self, 
                        new_annotations_file: str,
                        batch_size: int = 100) -> Dict[str, Any]:
        """
        Update multiple entries from a new annotations file.
        
        Args:
            new_annotations_file: Path to CSV with new manual annotations
            batch_size: Number of entries to process per batch
            
        Returns:
            Dictionary with batch update results
        """
        logger.info(f"Starting batch update from {new_annotations_file}")
        
        # Create backup before batch update
        backup_file = self._create_backup()
        
        # Load new annotations
        new_annotations_df = pd.read_csv(new_annotations_file)
        logger.info(f"Loaded {len(new_annotations_df)} new annotations")
        
        # Process in batches
        batch_results = []
        updated_count = 0
        error_count = 0
        
        for i in range(0, len(new_annotations_df), batch_size):
            batch = new_annotations_df.iloc[i:i+batch_size]
            batch_start = i + 1
            batch_end = min(i + batch_size, len(new_annotations_df))
            
            logger.info(f"Processing batch {batch_start}-{batch_end}")
            
            batch_result = {
                'batch_number': (i // batch_size) + 1,
                'batch_range': f"{batch_start}-{batch_end}",
                'updated_entries': [],
                'errors': []
            }
            
            for _, row in batch.iterrows():
                try:
                    wiki_index = int(row['wiki_index'])
                    
                    # Prepare annotation data
                    annotation_data = {
                        'manual_fcc_id': row.get('manual_fcc_id'),
                        'manual_confidence': row.get('manual_confidence'),
                        'manual_is_correct': row.get('manual_is_correct'),
                        'manual_notes': row.get('manual_notes', ''),
                        'reviewer_initials': row.get('reviewer_initials')
                    }
                    
                    # Update the entry
                    update_result = self.update_single_entry(
                        wiki_index, 
                        annotation_data,
                        update_reason="batch_manual_annotation"
                    )
                    
                    batch_result['updated_entries'].append(update_result)
                    updated_count += 1
                    
                except Exception as e:
                    error_entry = {
                        'wiki_index': row.get('wiki_index', 'unknown'),
                        'error': str(e)
                    }
                    batch_result['errors'].append(error_entry)
                    error_count += 1
                    logger.error(f"Error updating wiki_index {row.get('wiki_index')}: {e}")
            
            batch_results.append(batch_result)
        
        # Update version number
        self.current_version += 1
        
        # Save updated results
        self._save_consolidated_results()
        
        # Generate update summary
        summary = {
            'update_timestamp': datetime.now().isoformat(),
            'source_file': new_annotations_file,
            'backup_file': backup_file,
            'total_annotations_processed': len(new_annotations_df),
            'successfully_updated': updated_count,
            'errors': error_count,
            'new_version': self.current_version,
            'batch_results': batch_results,
            'update_statistics': self._calculate_update_statistics()
        }
        
        # Save update summary
        self._save_update_summary(summary)
        
        logger.info(f"Batch update completed: {updated_count} updated, {error_count} errors")
        
        return summary
    
    def _calculate_update_statistics(self) -> Dict[str, Any]:
        """Calculate statistics about the updates performed."""
        if not self.update_history:
            return {}
        
        # Count changes by type
        fcc_id_changes = sum(1 for u in self.update_history if u.previous_fcc_id != u.new_fcc_id)
        confidence_increases = sum(1 for u in self.update_history if u.new_confidence > u.previous_confidence)
        confidence_decreases = sum(1 for u in self.update_history if u.new_confidence < u.previous_confidence)
        source_changes = sum(1 for u in self.update_history if u.previous_source != u.new_source)
        
        # Reviewer statistics
        reviewers = [u.reviewer_initials for u in self.update_history if u.reviewer_initials]
        reviewer_counts = pd.Series(reviewers).value_counts().to_dict() if reviewers else {}
        
        return {
            'total_updates': len(self.update_history),
            'fcc_id_changes': fcc_id_changes,
            'confidence_increases': confidence_increases,
            'confidence_decreases': confidence_decreases,
            'source_changes': source_changes,
            'reviewer_contributions': reviewer_counts,
            'average_confidence_change': np.mean([u.new_confidence - u.previous_confidence for u in self.update_history])
        }
    
    def _save_consolidated_results(self):
        """Save updated consolidated results to file."""
        # Add version metadata if not present
        if 'version' not in self.df.columns:
            self.df['version'] = self.current_version
        
        # Save to original file
        self.df.to_csv(self.consolidated_file, index=False)
        logger.info(f"Saved updated results to {self.consolidated_file}")
        
        # Also save versioned copy
        if self.enable_versioning:
            versioned_file = self.consolidated_file.parent / f"{self.consolidated_file.stem}_v{self.current_version}.csv"
            self.df.to_csv(versioned_file, index=False)
            logger.info(f"Saved versioned copy to {versioned_file}")
    
    def _save_update_summary(self, summary: Dict[str, Any]):
        """Save update summary to JSON file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_file = self.consolidated_file.parent / f"update_summary_{timestamp}.json"
        
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        logger.info(f"Saved update summary to {summary_file}")
    
    def get_update_history(self) -> List[Dict[str, Any]]:
        """Get the complete update history."""
        return [
            {
                'timestamp': record.timestamp.isoformat(),
                'wiki_index': record.wiki_index,
                'previous_fcc_id': record.previous_fcc_id,
                'new_fcc_id': record.new_fcc_id,
                'previous_confidence': record.previous_confidence,
                'new_confidence': record.new_confidence,
                'previous_source': record.previous_source,
                'new_source': record.new_source,
                'update_reason': record.update_reason,
                'reviewer_initials': record.reviewer_initials,
                'version_increment': record.version_increment
            }
            for record in self.update_history
        ]
    
    def rollback_to_version(self, target_version: int) -> Dict[str, Any]:
        """
        Rollback to a specific version using backup files.
        
        Args:
            target_version: Version number to rollback to
            
        Returns:
            Dictionary with rollback result
        """
        if not self.enable_versioning:
            raise ValueError("Versioning is not enabled for this updater")
        
        # Find backup file for target version
        backup_pattern = f"*_v{target_version}.csv"
        backup_files = list(self.backup_dir.glob(backup_pattern))
        
        if not backup_files:
            raise FileNotFoundError(f"No backup found for version {target_version}")
        
        # Use most recent backup for the target version
        backup_file = max(backup_files, key=lambda f: f.stat().st_mtime)
        
        logger.info(f"Rolling back to version {target_version} using {backup_file}")
        
        # Create backup of current state before rollback
        current_backup = self._create_backup()
        
        # Restore from backup
        shutil.copy2(backup_file, self.consolidated_file)
        
        # Reload data
        self.df = pd.read_csv(self.consolidated_file)
        self.current_version = target_version
        
        # Clear update history (as it's no longer valid)
        self.update_history = []
        
        result = {
            'rollback_timestamp': datetime.now().isoformat(),
            'target_version': target_version,
            'backup_file_used': str(backup_file),
            'current_state_backup': current_backup,
            'entries_count': len(self.df)
        }
        
        logger.info(f"Rollback completed to version {target_version}")
        
        return result
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the consolidated data."""
        stats = {
            'data_overview': {
                'total_entries': len(self.df),
                'current_version': self.current_version,
                'entries_with_final_fcc_id': len(self.df[self.df['final_fcc_id'].notna()]),
                'average_confidence': float(self.df['final_confidence'].mean()) if 'final_confidence' in self.df.columns else 0
            },
            'source_distribution': {},
            'confidence_distribution': {},
            'update_history_summary': self._calculate_update_statistics()
        }
        
        # Source distribution
        if 'final_source' in self.df.columns:
            stats['source_distribution'] = self.df['final_source'].value_counts().to_dict()
        
        # Confidence distribution
        if 'final_confidence' in self.df.columns:
            stats['confidence_distribution'] = {
                'high_confidence_count': len(self.df[self.df['final_confidence'] >= 0.8]),
                'medium_confidence_count': len(self.df[(self.df['final_confidence'] >= 0.5) & (self.df['final_confidence'] < 0.8)]),
                'low_confidence_count': len(self.df[self.df['final_confidence'] < 0.5])
            }
        
        return stats


def quick_update(consolidated_file: str, 
                new_annotations_file: str,
                output_dir: str = None) -> Dict[str, Any]:
    """
    Convenience function for quick incremental updates.
    
    Args:
        consolidated_file: Path to existing consolidated results
        new_annotations_file: Path to new manual annotations
        output_dir: Optional output directory (defaults to same as consolidated_file)
        
    Returns:
        Update summary
    """
    # Set up backup directory
    backup_dir = output_dir or Path(consolidated_file).parent / "incremental_backups"
    
    # Perform update
    updater = IncrementalUpdater(
        consolidated_file=consolidated_file,
        backup_dir=backup_dir,
        enable_versioning=True
    )
    
    return updater.update_from_file(new_annotations_file)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python incremental_updates.py <consolidated_file> <new_annotations_file>")
        sys.exit(1)
    
    consolidated_file = sys.argv[1]
    new_annotations_file = sys.argv[2]
    
    print("Router Matching Incremental Updates")
    print("=" * 40)
    
    try:
        summary = quick_update(consolidated_file, new_annotations_file)
        
        print(f"\n✓ Update completed successfully!")
        print(f"Updated: {summary['successfully_updated']} entries")
        print(f"Errors: {summary['errors']} entries")
        print(f"New version: {summary['new_version']}")
        
        if summary['errors'] > 0:
            print(f"\nCheck the update summary for error details.")
        
    except Exception as e:
        print(f"\n✗ Update failed: {e}")
        import traceback
        traceback.print_exc()