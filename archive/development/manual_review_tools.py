"""
Manual Review Tools for Router Matching Results

This module provides classes and functions for manually reviewing and annotating
router matching results between Wikipedia devices and FCC records.

Classes:
    DataLoader: Handles loading and preparing data for manual review
    SessionManager: Manages review sessions with progress tracking
    CandidateDisplayFormatter: Formats candidate information for display
    ManualReviewInterface: Interactive widget-based interface for manual review

Functions:
    load_and_analyze_annotations: Load and combine annotation files
    create_ground_truth_from_annotations: Create ground truth from annotations
    evaluate_model_performance: Evaluate model performance against ground truth
    create_analysis_tools: Create interactive analysis tools
    create_analysis_dashboard: Create statistics dashboard
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# Widget imports
import ipywidgets as widgets
from IPython.display import display, clear_output, HTML
from ipywidgets import (
    VBox, HBox, Button, Dropdown, RadioButtons, 
    Textarea, Label, HTML as HTMLWidget, IntProgress,
    Checkbox, SelectMultiple, Output, Layout
)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """Handles loading and preparing data for manual review."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.wiki_df = None
        self.results_df = None
        self.detailed_candidates = None
        
    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load all required datasets."""
        print("Loading datasets...")
        
        # Load complete results (summary)
        results_path = Path("complete_results.csv")
        if results_path.exists():
            self.results_df = pd.read_csv(results_path)
            print(f"✓ Loaded complete results: {len(self.results_df)} records")
        else:
            print("⚠ complete_results.csv not found")
            
        # Load detailed candidates
        candidates_path = Path("complete_results_detailed_candidates.csv")
        if candidates_path.exists():
            self.detailed_candidates = pd.read_csv(candidates_path)
            print(f"✓ Loaded detailed candidates: {len(self.detailed_candidates)} records")
        else:
            print("⚠ complete_results_detailed_candidates.csv not found")
            
        # Create wiki_df from results_df (since it contains the wiki info)
        if self.results_df is not None:
            self.wiki_df = self.results_df[['wiki_index', 'brand_norm', 'device_norm', 'year']].copy()
            # Add columns that might be referenced by the interface
            self.wiki_df['brand_x'] = self.wiki_df['brand_norm']  # For compatibility
            self.wiki_df['final_device'] = self.wiki_df['device_norm']
            self.wiki_df['rel_year'] = self.wiki_df['year']
            self.wiki_df['final_product'] = self.wiki_df['device_norm']  # Fallback
            print(f"✓ Created wiki dataset: {len(self.wiki_df)} records")
            
        return self.wiki_df, self.results_df, self.detailed_candidates
    
    def prepare_review_data(self) -> pd.DataFrame:
        """Prepare and merge data for review interface."""
        if self.results_df is None:
            raise ValueError("Results data must be loaded first")
            
        # Use results_df directly as review data
        review_df = self.results_df.copy()
        
        print(f"✓ Prepared review data: {len(review_df)} records")
        return review_df
    


class SessionManager:
    """Manages review sessions with progress tracking and resume capability."""
    
    def __init__(self, config: Dict, annotations_dir: Path):
        self.config = config
        self.annotations_dir = annotations_dir
        self.session_file = annotations_dir / config['session_file']
        self.annotations = {}
        self.current_index = 0
        self.review_queue = []
        self.session_id = None
        self.start_time = None
        self.review_df = None  # Will be set by the interface
        
    def set_review_data(self, review_df: pd.DataFrame):
        """Set the review data for queue generation."""
        self.review_df = review_df
        
    def set_detailed_candidates(self, detailed_candidates_df: pd.DataFrame):
        """Set the detailed candidates data for ground truth filtering."""
        self.detailed_candidates_df = detailed_candidates_df
        
    def start_session(self, queue_type: str = 'score_desc', save_dropped: bool = True) -> str:
        """Start a new review session."""
        self.session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.start_time = datetime.now()
        
        # Generate review queue based on strategy
        self.review_queue = self._generate_queue(queue_type, save_dropped)
        
        print(f"Started session {self.session_id} with {len(self.review_queue)} items")
        return self.session_id
    
    def load_session(self) -> bool:
        """Load existing session if available."""
        if self.session_file.exists():
            try:
                with open(self.session_file, 'r') as f:
                    session_data = json.load(f)
                
                self.session_id = session_data['session_id']
                self.current_index = session_data['current_index']
                self.review_queue = session_data['review_queue']
                self.annotations = session_data['annotations']
                self.start_time = datetime.fromisoformat(session_data['start_time'])
                
                print(f"Loaded session {self.session_id}")
                print(f"Progress: {self.current_index}/{len(self.review_queue)} ({len(self.annotations)} annotated)")
                return True
            except Exception as e:
                print(f"Could not load session: {e}")
                return False
        return False
    
    def save_session(self):
        """Save current session state."""
        session_data = {
            'session_id': self.session_id,
            'current_index': self.current_index,
            'review_queue': self.review_queue,
            'annotations': self.annotations,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'last_saved': datetime.now().isoformat()
        }
        
        with open(self.session_file, 'w') as f:
            json.dump(session_data, f, indent=2)
    
    def _generate_queue(self, queue_type: str, save_dropped: bool = False) -> List[int]:
        """Generate review queue based on prioritization strategy."""
        if self.review_df is None:
            raise ValueError("Review data must be set before generating queue")
            
        # Track all dropped entries with reasons
        all_dropped = []
        
        # Start with all entries, none filtered yet
        filtered_df = self.review_df.copy()
        filtered_df['filter_reason'] = 'None'
        
        if self.detailed_candidates_df is not None:
            # Find wiki_index values that have ground truth candidates
            ground_truth_indices = self.detailed_candidates_df[
                self.detailed_candidates_df['is_ground_truth'] == True
            ]['wiki_index'].unique()
            
            # Mark ground truth entries for tracking
            ground_truth_mask = filtered_df.index.isin(ground_truth_indices)
            ground_truth_entries = filtered_df[ground_truth_mask].copy()
            ground_truth_entries['filter_reason'] = 'Ground truth'
            all_dropped.append(ground_truth_entries)
            
            # Filter out ground truth entries
            filtered_df = filtered_df[~ground_truth_mask]
            print(f"Filtered out {len(ground_truth_indices)} entries with ground truth")
            
        # Filter out perfect scores (1.0) unless there are multiple perfect matches
        perfect_score_indices = []
        if 'best_score' in filtered_df.columns:
            # Find entries with perfect scores
            perfect_scores = filtered_df[filtered_df['best_score'] == 1.0]
            print(f"Found {len(perfect_scores)} entries with perfect scores")
            
            if len(perfect_scores) > 0:
                # Check if there are multiple perfect matches by looking at detailed candidates
                for idx in perfect_scores.index:
                    if self.detailed_candidates_df is not None:
                        # Count perfect score candidates for this wiki entry
                        candidates_for_entry = self.detailed_candidates_df[
                            self.detailed_candidates_df['wiki_index'] == idx
                        ]
                        perfect_candidates = candidates_for_entry[
                            candidates_for_entry['ensemble_score'] == 1.0
                        ]
                        
                        print(f"Wiki index {idx}: {len(perfect_candidates)} perfect candidates")
                        
                        # Only skip if there's exactly one perfect match
                        if len(perfect_candidates) == 1:
                            perfect_score_indices.append(idx)
                            print(f"  -> Will skip wiki index {idx} (single perfect match)")
                        else:
                            print(f"  -> Will keep wiki index {idx} (multiple perfect matches)")
                
                # Filter out single perfect matches
                if perfect_score_indices:
                    # Mark perfect score entries for tracking
                    perfect_score_mask = filtered_df.index.isin(perfect_score_indices)
                    perfect_score_entries = filtered_df[perfect_score_mask].copy()
                    perfect_score_entries['filter_reason'] = 'Perfect score'
                    all_dropped.append(perfect_score_entries)
                    
                    filtered_df = filtered_df[~perfect_score_mask]
                    print(f"Filtered out {len(perfect_score_indices)} entries with single perfect scores: {perfect_score_indices[:10]}")
            
        # Remove duplicate FCC IDs - keep the highest scoring entry for each FCC ID
        if 'best_fcc_id' in filtered_df.columns:
            # Sort by score first to ensure we keep the highest scoring duplicate
            filtered_df = filtered_df.sort_values('best_score', ascending=False)
            
            # Count duplicates before removal
            before_count = len(filtered_df)
            duplicate_fccids = filtered_df[filtered_df.duplicated(subset=['best_fcc_id'], keep=False)]
            unique_duplicate_fccids = duplicate_fccids['best_fcc_id'].unique()
            
            # Get the entries that will be dropped (duplicates that aren't kept)
            temp_df = filtered_df.drop_duplicates(subset=['best_fcc_id'], keep='first')
            after_count = len(temp_df)
            
            # Mark duplicate entries for tracking (before removing them)
            if before_count > after_count:
                # Find which entries were dropped
                kept_indices = temp_df.index
                duplicate_entries = filtered_df[~filtered_df.index.isin(kept_indices)].copy()
                duplicate_entries['filter_reason'] = 'Duplicate FCC ID'
                all_dropped.append(duplicate_entries)
            
            # Remove duplicates, keeping the first (highest scoring) entry for each FCC ID
            filtered_df = temp_df
            
            if before_count > after_count:
                print(f"Removed {before_count - after_count} duplicate FCC IDs ({len(unique_duplicate_fccids)} unique FCC IDs had duplicates)")
                print(f"Example duplicate FCC IDs: {list(unique_duplicate_fccids[:5])}")
        
        print(f"Final review queue will contain {len(filtered_df)} entries")
        
        # Save dropped entries if requested
        if save_dropped and all_dropped:
            # Concatenate all dropped entries
            all_dropped_df = pd.concat(all_dropped, ignore_index=True)
            
            # Save to CSV with timestamp
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"dropped_entries_{timestamp}.csv"
            all_dropped_df.to_csv(filename, index=False)
            print(f"Saved {len(all_dropped_df)} dropped entries to {filename}")
            
            # Print summary
            reason_counts = all_dropped_df['filter_reason'].value_counts()
            print("Dropped entries by reason:")
            for reason, count in reason_counts.items():
                print(f"  {reason}: {count}")
        
        # Save un-dropped entries (review queue entries) if requested
        if save_dropped:
            # Also save the entries that passed all filters
            final_entries = filtered_df.copy()
            final_entries['filter_reason'] = 'Passed all filters'
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            final_filename = f"review_queue_entries_{timestamp}.csv"
            final_entries.to_csv(final_filename, index=False)
            print(f"Saved {len(final_entries)} review queue entries to {final_filename}")
            
        if queue_type == 'score_desc':
            # Sort by best_score in descending order (highest scores first)
            sorted_df = filtered_df.sort_values('best_score', ascending=False)
        else:
            # Default to score descending order
            sorted_df = filtered_df.sort_values('best_score', ascending=False)
        
        return sorted_df.index.tolist()
    
    def get_current_item(self) -> Optional[pd.Series]:
        """Get current item for review."""
        if self.review_df is None or self.current_index >= len(self.review_queue):
            return None
        
        wiki_idx = self.review_queue[self.current_index]
        return self.review_df.loc[wiki_idx]
    
    def add_annotation(self, annotation: Dict):
        """Add annotation for current item."""
        if self.current_index < len(self.review_queue):
            wiki_idx = self.review_queue[self.current_index]
            annotation['wiki_index'] = wiki_idx
            annotation['timestamp'] = datetime.now().isoformat()
            annotation['session_id'] = self.session_id
            
            self.annotations[str(wiki_idx)] = annotation
    
    def next_item(self) -> bool:
        """Move to next item. Returns True if more items available."""
        self.current_index += 1
        return self.current_index < len(self.review_queue)
    
    def previous_item(self) -> bool:
        """Move to previous item. Returns True if successful."""
        if self.current_index > 0:
            self.current_index -= 1
            return True
        return False
    
    def get_progress(self) -> Dict:
        """Get current progress statistics."""
        total = len(self.review_queue)
        completed = len(self.annotations)
        current = self.current_index + 1
        
        return {
            'total': total,
            'completed': completed,
            'current': current,
            'percent_complete': (completed / total * 100) if total > 0 else 0,
            'percent_reviewed': (current / total * 100) if total > 0 else 0
        }
    
    def export_annotations(self) -> str:
        """Export annotations to CSV file."""
        if not self.annotations:
            return "No annotations to export"
        
        # Convert annotations to DataFrame
        annotations_list = []
        for wiki_idx, annotation in self.annotations.items():
            annotations_list.append(annotation)
        
        annotations_df = pd.DataFrame(annotations_list)
        
        # Export to CSV
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"annotations_{self.session_id}_{timestamp}.csv"
        filepath = self.annotations_dir / filename
        
        annotations_df.to_csv(filepath, index=False)
        
        return f"Exported {len(annotations_df)} annotations to {filepath}"


class CandidateDisplayFormatter:
    """Formats candidate information for display in the review interface."""
    
    @staticmethod
    def format_wiki_info(wiki_row: pd.Series) -> str:
        """Format Wikipedia device information for display."""
        # Get the best score and format it
        best_score = wiki_row.get('best_score', 'N/A')
        if isinstance(best_score, (int, float)):
            best_score = f"{best_score:.3f}"
        
        html = f"""
        <div style='background-color: #f0f8ff; padding: 15px; border-radius: 8px; height: 100%; box-sizing: border-box;'>
            <h3 style='color: #2c5aa0; margin-top: 0; margin-bottom: 15px;'>📱 Wikipedia Device</h3>
            
            <div style='margin-bottom: 10px;'>
                <strong style='color: #2c5aa0;'>Brand:</strong><br>
                <span style='font-size: 16px;'>{wiki_row.get('brand_norm', 'N/A')}</span>
            </div>
            
            <div style='margin-bottom: 10px;'>
                <strong style='color: #2c5aa0;'>Device:</strong><br>
                <span style='font-size: 16px;'>{wiki_row.get('device_norm', 'N/A')}</span>
            </div>
            
            <div style='margin-bottom: 15px;'>
                <strong style='color: #2c5aa0;'>Year:</strong><br>
                <span style='font-size: 16px;'>{wiki_row.get('year', 'N/A')}</span>
            </div>
            
            <hr style='margin: 15px 0; border: 1px solid #e0e0e0;'>
            
            <div style='margin-bottom: 10px;'>
                <strong style='color: #666;'>Current Best Match:</strong><br>
                <code style='background-color: #f9f9f9; padding: 2px 4px; border-radius: 3px;'>{wiki_row.get('best_fcc_id', 'N/A')}</code>
            </div>
            
            <div style='margin-bottom: 10px;'>
                <strong style='color: #666;'>Score:</strong> {best_score}
            </div>
            
            <div>
                <strong style='color: #666;'>Confidence:</strong> 
                <span style='background-color: #e9ecef; padding: 2px 6px; border-radius: 3px; font-size: 12px;'>
                    {wiki_row.get('confidence_level', 'N/A')}
                </span>
            </div>
        </div>
        """
        
        return html
    
    @staticmethod
    def get_candidates_for_wiki(wiki_row: pd.Series, detailed_candidates_df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
        """Get top candidates for a specific wiki entry."""
        if detailed_candidates_df is None:
            return pd.DataFrame()
        
        wiki_idx = wiki_row.name if hasattr(wiki_row, 'name') else wiki_row.get('wiki_index')
        
        # Filter candidates for this wiki entry
        candidates = detailed_candidates_df[
            detailed_candidates_df['wiki_index'] == wiki_idx
        ].copy()
        
        # Sort by ensemble score if available, otherwise by rank
        if 'ensemble_score' in candidates.columns:
            candidates = candidates.sort_values('ensemble_score', ascending=False)
        elif 'rank' in candidates.columns:
            candidates = candidates.sort_values('rank', ascending=True)
        
        # Remove duplicate FCC IDs, keeping the highest scoring candidate for each FCC ID
        if 'fccid' in candidates.columns and len(candidates) > 0:
            before_count = len(candidates)
            candidates = candidates.drop_duplicates(subset=['fccid'], keep='first')
            after_count = len(candidates)
            
            if before_count > after_count:
                print(f"Removed {before_count - after_count} duplicate FCC IDs from candidates for wiki index {wiki_idx}")
        
        return candidates.head(top_k)
    
    @staticmethod
    def format_candidates_table(candidates_df: pd.DataFrame, wiki_row: pd.Series) -> str:
        """Format candidates table for display."""
        if candidates_df.empty:
            return "<div style='padding: 20px; text-align: center; color: #666;'>No candidates found</div>"
        
        html = """
        <div style='background-color: #f9f9f9; padding: 15px; border-radius: 8px; height: 100%; box-sizing: border-box;'>
            <h3 style='color: #2c5aa0; margin-top: 0; margin-bottom: 15px;'>🔍 Top FCC Candidates</h3>
            <div style='overflow-y: auto; max-height: 500px;'>
                <table style='width: 100%; border-collapse: collapse; font-size: 11px;'>
                    <thead style='position: sticky; top: 0; background-color: #e6f3ff;'>
                        <tr>
                            <th style='border: 1px solid #ddd; padding: 6px; text-align: left; min-width: 40px;'>#</th>
                            <th style='border: 1px solid #ddd; padding: 6px; text-align: left; min-width: 80px;'>FCC ID</th>
                            <th style='border: 1px solid #ddd; padding: 6px; text-align: left; min-width: 120px;'>Product</th>
                            <th style='border: 1px solid #ddd; padding: 6px; text-align: left; min-width: 80px;'>Applicant</th>
                            <th style='border: 1px solid #ddd; padding: 6px; text-align: left; min-width: 50px;'>Year</th>
                            <th style='border: 1px solid #ddd; padding: 6px; text-align: left; min-width: 60px;'>Score</th>
                        </tr>
                    </thead>
                    <tbody>
        """
        
        best_fcc_id = wiki_row.get('best_fcc_id') if 'best_fcc_id' in wiki_row else None
        
        for idx, (_, candidate) in enumerate(candidates_df.iterrows(), 1):
            fccid = candidate.get('fccid', 'N/A')
            method = candidate.get('method', 'N/A')
            rank = candidate.get('rank', idx)
            product = candidate.get('product_description', 'N/A')
            applicant = candidate.get('applicant', 'N/A')
            year = candidate.get('year', 'N/A')
            is_gt = candidate.get('is_ground_truth', False)
            
            # Get score (try ensemble first, then others)
            score = candidate.get('ensemble_score', candidate.get('score', 'N/A'))
            if isinstance(score, (int, float)):
                score = f"{score:.3f}"
            
            # Highlight if this matches best match
            row_style = "background-color: #d4edda;" if best_fcc_id and fccid == best_fcc_id else ""
            
            # Highlight if ground truth
            if is_gt:
                row_style = "background-color: #fff3cd;"
            
            # Truncate long text and handle NaN values
            product_str = str(product) if product is not None and pd.notna(product) else 'N/A'
            applicant_str = str(applicant) if applicant is not None and pd.notna(applicant) else 'N/A'
            
            product = (product_str[:50] + '...') if len(product_str) > 50 else product_str
            applicant = (applicant_str[:30] + '...') if len(applicant_str) > 30 else applicant_str
            
            html += f"""
                <tr style='{row_style}'>
                    <td style='border: 1px solid #ddd; padding: 4px; text-align: center; font-weight: bold;'>{rank}</td>
                    <td style='border: 1px solid #ddd; padding: 4px; font-weight: bold; color: #2c5aa0;'>{fccid}</td>
                    <td style='border: 1px solid #ddd; padding: 4px;'>{product}</td>
                    <td style='border: 1px solid #ddd; padding: 4px;'>{applicant}</td>
                    <td style='border: 1px solid #ddd; padding: 4px; text-align: center;'>{year}</td>
                    <td style='border: 1px solid #ddd; padding: 4px; text-align: center;'>{score}</td>
                </tr>
            """
        
        html += """
                    </tbody>
                </table>
            </div>
            <p style='font-size: 10px; color: #666; margin-top: 10px; margin-bottom: 0;'>
                Green: Current best match | Yellow: Ground truth
            </p>
        </div>
        """
        
        return html


class ManualReviewInterface:
    """Interactive widget-based interface for manual review."""
    
    def __init__(self, session_manager: SessionManager, formatter: CandidateDisplayFormatter, 
                 detailed_candidates_df: pd.DataFrame, config: Dict):
        self.session_manager = session_manager
        self.formatter = formatter
        self.detailed_candidates_df = detailed_candidates_df
        self.config = config
        
        # Current state
        self.current_candidates = pd.DataFrame()
        self.auto_save_counter = 0
        
        # Create widgets
        self._create_widgets()
        self._setup_event_handlers()
    
    def _create_widgets(self):
        """Create all interface widgets."""
        
        # Header section
        self.header_html = HTMLWidget(
            value="<h2 style='color: #2c5aa0;'>🔍 Manual Review Interface</h2>",
            layout=Layout(margin='0 0 20px 0')
        )
        
        # Queue selection - single strategy: highest scores first
        self.queue_selector = Dropdown(
            options=[
                ('Highest Scores First', 'score_desc')
            ],
            value='score_desc',
            description='Review Queue:',
            layout=Layout(width='300px')
        )
        
        self.start_session_btn = Button(
            description='Start New Session',
            button_style='success',
            layout=Layout(width='150px')
        )
        
        self.load_session_btn = Button(
            description='Load Session',
            button_style='info',
            layout=Layout(width='120px')
        )
        
        # Progress tracking
        self.progress_bar = IntProgress(
            value=0,
            min=0,
            max=100,
            bar_style='info',
            layout=Layout(width='100%')
        )
        
        self.progress_label = Label(value="No active session")
        
        # Content display areas
        self.wiki_display = HTMLWidget(
            value="",
            layout=Layout(width='100%', min_height='200px')
        )
        
        self.candidates_display = HTMLWidget(
            value="",
            layout=Layout(width='100%', min_height='400px')
        )
        
        # Annotation controls
        self.match_selector = Dropdown(
            options=[('Select...', '')],
            description='Correct Match:',
            layout=Layout(width='400px')
        )
        
        self.confidence_selector = Dropdown(
            options=[
                ('Very Confident', 'very_confident'),
                ('Confident', 'confident'),
                ('Somewhat Confident', 'somewhat_confident'),
                ('Not Confident', 'not_confident')
            ],
            value='confident',
            description='Confidence:',
            layout=Layout(width='300px')
        )
        
        self.notes_area = Textarea(
            placeholder='Optional notes about this annotation...',
            description='Notes:',
            layout=Layout(width='100%', height='100px')
        )
        
        # Navigation buttons
        self.previous_btn = Button(
            description='← Previous',
            button_style='',
            layout=Layout(width='100px')
        )
        
        self.save_annotation_btn = Button(
            description='Save & Next →',
            button_style='success',
            layout=Layout(width='120px')
        )
        
        self.skip_btn = Button(
            description='Skip →',
            button_style='warning',
            layout=Layout(width='80px')
        )
        
        # Session management buttons
        self.save_session_btn = Button(
            description='Save Session',
            button_style='info',
            layout=Layout(width='120px')
        )
        
        self.export_btn = Button(
            description='Export Annotations',
            button_style='primary',
            layout=Layout(width='150px')
        )
        
        # Status output
        self.status_output = Output(layout=Layout(width='100%', max_height='100px'))
    
    def _setup_event_handlers(self):
        """Set up event handlers for all widgets."""
        self.start_session_btn.on_click(self._on_start_session)
        self.load_session_btn.on_click(self._on_load_session)
        self.previous_btn.on_click(self._on_previous)
        self.save_annotation_btn.on_click(self._on_save_annotation)
        self.skip_btn.on_click(self._on_skip)
        self.save_session_btn.on_click(self._on_save_session)
        self.export_btn.on_click(self._on_export)
    
    def _on_start_session(self, button):
        """Handle start session button click."""
        with self.status_output:
            clear_output(wait=True)
            queue_type = self.queue_selector.value
            session_id = self.session_manager.start_session(queue_type)
            print(f"✓ Started session: {session_id}")
            self._update_display()
    
    def _on_load_session(self, button):
        """Handle load session button click."""
        with self.status_output:
            clear_output(wait=True)
            if self.session_manager.load_session():
                print("✓ Session loaded successfully")
                self._update_display()
            else:
                print("⚠ No saved session found")
    
    def _on_previous(self, button):
        """Handle previous button click."""
        if self.session_manager.previous_item():
            self._update_display()
        else:
            with self.status_output:
                clear_output(wait=True)
                print("Already at first item")
    
    def _on_save_annotation(self, button):
        """Handle save annotation button click."""
        # Save the annotation first
        success = self._save_current_annotation()
        
        # Only proceed if save was successful
        if success:
            if self.session_manager.next_item():
                self._update_display()
            else:
                with self.status_output:
                    clear_output(wait=True)
                    print("🎉 Review complete! All items have been processed.")
                self._disable_navigation()
    
    def _on_skip(self, button):
        """Handle skip button click."""
        if self.session_manager.next_item():
            self._update_display()
        else:
            with self.status_output:
                clear_output(wait=True)
                print("🎉 Review complete! All items have been processed.")
                self._disable_navigation()
    
    def _on_save_session(self, button):
        """Handle save session button click."""
        self.session_manager.save_session()
        with self.status_output:
            clear_output(wait=True)
            print("✓ Session saved")
    
    def _on_export(self, button):
        """Handle export button click."""
        result = self.session_manager.export_annotations()
        with self.status_output:
            clear_output(wait=True)
            print(f"✓ {result}")
    
    def _save_current_annotation(self):
        """Save the current annotation. Returns True if successful, False otherwise."""
        selected_match = self.match_selector.value
        confidence = self.confidence_selector.value
        notes = self.notes_area.value
        
        if not selected_match or selected_match == '':
            with self.status_output:
                clear_output(wait=True)
                print("⚠ Please select a match option")
            return False
        
        try:
            annotation = {
                'selected_match': selected_match,
                'confidence': confidence,
                'notes': notes,
                'reviewer': 'manual_review',  # Could be made configurable
                'candidates_shown': len(self.current_candidates)
            }
            
            self.session_manager.add_annotation(annotation)
            
            # Auto-save periodically
            self.auto_save_counter += 1
            if self.auto_save_counter >= self.config['auto_save_interval']:
                self.session_manager.save_session()
                self.auto_save_counter = 0
            
            # Clear form - reset to "Select..." option
            self.match_selector.value = ''  # This should now work since '' is always the first option
            self.notes_area.value = ''
            
            with self.status_output:
                clear_output(wait=True)
                print("✓ Annotation saved")
            
            return True
            
        except Exception as e:
            with self.status_output:
                clear_output(wait=True)
                print(f"❌ Error saving annotation: {e}")
            return False
    
    def _update_display(self):
        """Update the display with current item."""
        current_item = self.session_manager.get_current_item()
        
        if current_item is None:
            self.wiki_display.value = "<div style='padding: 20px; text-align: center;'>No items to review</div>"
            self.candidates_display.value = ""
            return
        
        # Update wiki display
        self.wiki_display.value = self.formatter.format_wiki_info(current_item)
        
        # Get and display candidates
        self.current_candidates = self.formatter.get_candidates_for_wiki(
            current_item, 
            self.detailed_candidates_df, 
            self.config['top_k_display']
        )
        
        self.candidates_display.value = self.formatter.format_candidates_table(
            self.current_candidates, current_item
        )
        
        # Update match selector options
        options = [('Select...', ''), ('No Match Found', 'no_match')]
        
        for idx, (_, candidate) in enumerate(self.current_candidates.iterrows(), 1):
            fccid = candidate.get('fccid', 'N/A')
            product = candidate.get('product_description', candidate.get('product', 'N/A'))
            
            # Convert to string and handle NaN/None values
            product_str = str(product) if product is not None and pd.notna(product) else 'N/A'
            
            # Truncate if too long
            if len(product_str) > 40:
                product_display = product_str[:40] + '...'
            else:
                product_display = product_str
                
            label = f"#{idx}: {fccid} - {product_display}"
            options.append((label, fccid))
        
        self.match_selector.options = options
        
        # Update progress
        progress = self.session_manager.get_progress()
        self.progress_bar.value = int(progress['percent_reviewed'])
        self.progress_label.value = (
            f"Item {progress['current']}/{progress['total']} | "
            f"Annotated: {progress['completed']} ({progress['percent_complete']:.1f}%)"
        )
        
        # Update navigation button states
        self.previous_btn.disabled = (self.session_manager.current_index == 0)
    
    def _disable_navigation(self):
        """Disable navigation buttons when review is complete."""
        self.save_annotation_btn.disabled = True
        self.skip_btn.disabled = True
        self.previous_btn.disabled = True
    
    def display(self):
        """Display the complete interface."""
        # Session controls
        session_controls = HBox([
            self.queue_selector,
            self.start_session_btn,
            self.load_session_btn
        ])
        
        # Progress section
        progress_section = VBox([
            self.progress_label,
            self.progress_bar
        ])
        
        # Annotation controls
        annotation_controls = VBox([
            HBox([self.match_selector, self.confidence_selector]),
            self.notes_area
        ])
        
        # Navigation controls
        navigation_controls = HBox([
            self.previous_btn,
            self.save_annotation_btn,
            self.skip_btn
        ])
        
        # Management controls
        management_controls = HBox([
            self.save_session_btn,
            self.export_btn
        ])
        
        # Content section with side-by-side layout
        content_section = HBox([
            VBox([self.wiki_display], layout=Layout(width='40%', margin='0 10px 0 0')),
            VBox([self.candidates_display], layout=Layout(width='60%', margin='0 0 0 10px'))
        ], layout=Layout(width='100%'))
        
        # Complete interface
        interface = VBox([
            self.header_html,
            session_controls,
            progress_section,
            HTMLWidget(value="<hr style='margin: 20px 0;'>"),
            content_section,
            HTMLWidget(value="<hr style='margin: 20px 0;'>"),
            annotation_controls,
            navigation_controls,
            HTMLWidget(value="<hr style='margin: 20px 0;'>"),
            management_controls,
            self.status_output
        ])
        
        return interface


# Analysis Functions

def load_and_analyze_annotations(annotations_dir: Path) -> pd.DataFrame:
    """Load and combine all annotation files for analysis."""
    annotation_files = list(annotations_dir.glob("annotations_*.csv"))
    
    if not annotation_files:
        print("No annotation files found.")
        return pd.DataFrame()
    
    # Load and combine all annotation files
    all_annotations = []
    for file in annotation_files:
        df = pd.read_csv(file)
        df['source_file'] = file.name
        all_annotations.append(df)
    
    combined_df = pd.concat(all_annotations, ignore_index=True)
    
    # Remove duplicates (keep latest annotation for each wiki_index)
    combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'])
    combined_df = combined_df.sort_values('timestamp').drop_duplicates(
        subset=['wiki_index'], keep='last'
    )
    
    print(f"Loaded {len(combined_df)} unique annotations from {len(annotation_files)} files")
    return combined_df


def create_ground_truth_from_annotations(annotations_df: pd.DataFrame, 
                                       confidence_threshold: str = 'confident') -> pd.DataFrame:
    """Create ground truth dataset from high-confidence annotations."""
    
    # Define confidence levels
    confidence_levels = {
        'very_confident': 4,
        'confident': 3,
        'somewhat_confident': 2,
        'not_confident': 1
    }
    
    threshold_value = confidence_levels.get(confidence_threshold, 3)
    
    # Filter high-confidence annotations
    annotations_df['confidence_score'] = annotations_df['confidence'].map(confidence_levels)
    high_confidence = annotations_df[annotations_df['confidence_score'] >= threshold_value]
    
    # Create ground truth format
    ground_truth = high_confidence[['wiki_index', 'selected_match', 'confidence']].copy()
    ground_truth.columns = ['wiki_index', 'ground_truth_fccid', 'confidence']
    
    # Handle 'no_match' cases
    ground_truth.loc[ground_truth['ground_truth_fccid'] == 'no_match', 'ground_truth_fccid'] = None
    
    print(f"Created ground truth with {len(ground_truth)} high-confidence annotations")
    print(f"Matches: {ground_truth['ground_truth_fccid'].notna().sum()}")
    print(f"No matches: {ground_truth['ground_truth_fccid'].isna().sum()}")
    
    return ground_truth


def evaluate_model_performance(ground_truth_df: pd.DataFrame, 
                             results_df: pd.DataFrame,
                             method_column: str = 'ensemble_fccid_top1') -> Dict:
    """Evaluate model performance against ground truth annotations."""
    
    # Merge ground truth with results
    eval_df = ground_truth_df.merge(results_df, on='wiki_index', how='inner')
    
    if len(eval_df) == 0:
        return {"error": "No matching records found between ground truth and results"}
    
    # Calculate metrics
    total_items = len(eval_df)
    
    # Exact matches
    exact_matches = (eval_df['ground_truth_fccid'] == eval_df[method_column]).sum()
    
    # Handle cases where ground truth is None (no match)
    gt_no_match = eval_df['ground_truth_fccid'].isna()
    pred_no_match = eval_df[method_column].isna()
    
    # True positives: both have matches and they're the same
    true_positives = ((~gt_no_match) & (~pred_no_match) & 
                     (eval_df['ground_truth_fccid'] == eval_df[method_column])).sum()
    
    # True negatives: both indicate no match
    true_negatives = (gt_no_match & pred_no_match).sum()
    
    # False positives: ground truth is no match, but model predicts a match
    false_positives = (gt_no_match & (~pred_no_match)).sum()
    
    # False negatives: ground truth has match, but model predicts no match
    false_negatives = ((~gt_no_match) & pred_no_match).sum()
    
    # Calculate metrics
    accuracy = (true_positives + true_negatives) / total_items
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'total_items': total_items,
        'exact_matches': exact_matches,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'true_positives': true_positives,
        'true_negatives': true_negatives,
        'false_positives': false_positives,
        'false_negatives': false_negatives
    }


def create_analysis_tools(config: Dict):
    """Create interactive tools for annotation analysis."""
    
    load_btn = Button(description='Load Annotations', button_style='info')
    create_gt_btn = Button(description='Create Ground Truth', button_style='success')
    evaluate_btn = Button(description='Evaluate Performance', button_style='primary')
    
    confidence_selector = Dropdown(
        options=[
            ('Very Confident', 'very_confident'),
            ('Confident', 'confident'),
            ('Somewhat Confident', 'somewhat_confident')
        ],
        value='confident',
        description='Min Confidence:'
    )
    
    method_selector = Dropdown(
        options=[
            ('Ensemble Method', 'ensemble_fccid_top1'),
            ('Hybrid Method', 'hybrid_fccid_top1'),
            ('FAISS Method', 'faiss_fccid_top1')
        ],
        value='ensemble_fccid_top1',
        description='Method:'
    )
    
    analysis_output = Output()
    
    # State variables
    state = {'annotations_df': None, 'ground_truth_df': None}
    
    def on_load_click(button):
        with analysis_output:
            clear_output(wait=True)
            state['annotations_df'] = load_and_analyze_annotations(config['annotations_dir'])
    
    def on_create_gt_click(button):
        with analysis_output:
            clear_output(wait=True)
            if state['annotations_df'] is not None:
                state['ground_truth_df'] = create_ground_truth_from_annotations(
                    state['annotations_df'], confidence_selector.value
                )
            else:
                print("Please load annotations first")
    
    def on_evaluate_click(button):
        with analysis_output:
            clear_output(wait=True)
            if state['ground_truth_df'] is not None:
                # Try to get results_df from the current scope
                try:
                    import pandas as pd
                    results_df = pd.read_csv('complete_results.csv')
                    
                    metrics = evaluate_model_performance(
                        state['ground_truth_df'], 
                        results_df, 
                        method_selector.value
                    )
                    
                    print(f"📊 Performance Evaluation - {method_selector.value}")
                    print("=" * 50)
                    print(f"Total Items: {metrics['total_items']}")
                    print(f"Accuracy: {metrics['accuracy']:.3f}")
                    print(f"Precision: {metrics['precision']:.3f}")
                    print(f"Recall: {metrics['recall']:.3f}")
                    print(f"F1-Score: {metrics['f1_score']:.3f}")
                    print()
                    print(f"True Positives: {metrics['true_positives']}")
                    print(f"True Negatives: {metrics['true_negatives']}")
                    print(f"False Positives: {metrics['false_positives']}")
                    print(f"False Negatives: {metrics['false_negatives']}")
                except Exception as e:
                    print(f"Error loading results data: {e}")
                    print("Please ensure complete_results.csv is available")
            else:
                print("Please create ground truth first")
    
    load_btn.on_click(on_load_click)
    create_gt_btn.on_click(on_create_gt_click)
    evaluate_btn.on_click(on_evaluate_click)
    
    tools = VBox([
        HTMLWidget(value="<h3 style='color: #2c5aa0;'>🔧 Analysis Tools</h3>"),
        HBox([load_btn, create_gt_btn, evaluate_btn]),
        HBox([confidence_selector, method_selector]),
        analysis_output
    ])
    
    return tools


def create_analysis_dashboard(session_manager: SessionManager):
    """Create analysis dashboard for review statistics."""
    
    def show_stats():
        """Display current annotation statistics."""
        if not session_manager.annotations:
            print("No annotations available yet.")
            return
        
        # Convert annotations to DataFrame for analysis
        annotations_list = list(session_manager.annotations.values())
        df = pd.DataFrame(annotations_list)
        
        print(f"📊 Annotation Statistics (Session: {session_manager.session_id})")
        print("=" * 60)
        
        # Basic counts
        total_annotations = len(df)
        no_match_count = len(df[df['selected_match'] == 'no_match'])
        match_count = total_annotations - no_match_count
        
        print(f"Total Annotations: {total_annotations}")
        print(f"Matches Found: {match_count} ({match_count/total_annotations*100:.1f}%)")
        print(f"No Match: {no_match_count} ({no_match_count/total_annotations*100:.1f}%)")
        print()
        
        # Confidence distribution
        print("Confidence Distribution:")
        confidence_counts = df['confidence'].value_counts()
        for conf, count in confidence_counts.items():
            print(f"  {conf.replace('_', ' ').title()}: {count} ({count/total_annotations*100:.1f}%)")
        print()
        
        # Time analysis
        if len(annotations_list) > 1:
            times = pd.to_datetime([a['timestamp'] for a in annotations_list])
            duration = times.max() - times.min()
            avg_time_per_item = duration / len(annotations_list)
            print(f"Session Duration: {duration}")
            print(f"Average Time per Item: {avg_time_per_item}")
            print()
        
        # Notes analysis
        notes_count = len(df[df['notes'].notna() & (df['notes'] != '')])
        print(f"Items with Notes: {notes_count} ({notes_count/total_annotations*100:.1f}%)")
    
    def show_visualization():
        """Show visualization of annotation statistics."""
        if not session_manager.annotations:
            print("No annotations available for visualization.")
            return
        
        annotations_list = list(session_manager.annotations.values())
        df = pd.DataFrame(annotations_list)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Match vs No Match pie chart
        match_counts = df['selected_match'].apply(lambda x: 'Match' if x != 'no_match' else 'No Match').value_counts()
        axes[0].pie(match_counts.values, labels=match_counts.index, autopct='%1.1f%%', startangle=90)
        axes[0].set_title('Match Distribution')
        
        # Confidence distribution bar chart
        confidence_counts = df['confidence'].value_counts()
        confidence_labels = [c.replace('_', ' ').title() for c in confidence_counts.index]
        axes[1].bar(confidence_labels, confidence_counts.values)
        axes[1].set_title('Confidence Distribution')
        axes[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    # Create interactive buttons
    stats_btn = Button(description='Show Statistics', button_style='info')
    viz_btn = Button(description='Show Visualization', button_style='success')
    
    stats_output = Output()
    
    def on_stats_click(button):
        with stats_output:
            clear_output(wait=True)
            show_stats()
    
    def on_viz_click(button):
        with stats_output:
            clear_output(wait=True)
            show_visualization()
    
    stats_btn.on_click(on_stats_click)
    viz_btn.on_click(on_viz_click)
    
    dashboard = VBox([
        HTMLWidget(value="<h3 style='color: #2c5aa0;'>📊 Analysis Dashboard</h3>"),
        HBox([stats_btn, viz_btn]),
        stats_output
    ])
    
    return dashboard