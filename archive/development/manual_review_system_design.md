# Interactive Manual Review Prioritization System Design

This document outlines two comprehensive options for an interactive manual review system for router matching results, designed to help domain experts efficiently validate and annotate matching results for 5,977 wiki entries.

## System Requirements

- **Scale**: Review 5,977 wiki entries with their matching candidates
- **Users**: Domain experts with varying technical backgrounds
- **Data**: Ground truth validation (1,782 entries), method disagreements (200 entries), stratified sample (487 entries)
- **Integration**: Works with existing router_utils.py and analysis datasets
- **Output**: High-quality annotations for system improvement

---

## OPTION A: Jupyter Notebook Interactive System

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Jupyter Notebook Interface                  │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐   │
│  │ Queue Manager   │ │ Review Widget   │ │ Progress Panel  │   │
│  │ - Prioritization│ │ - Side-by-side  │ │ - Stats         │   │
│  │ - Filtering     │ │ - Annotation    │ │ - Export        │   │
│  │ - Navigation    │ │ - Validation    │ │ - Session Mgmt  │   │
│  └─────────────────┘ └─────────────────┘ └─────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                    Data Layer                                   │
│  ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐   │
│  │ CSV Data Files  │ │ Annotation      │ │ Progress        │   │
│  │ - Ground truth  │ │ Storage         │ │ Tracking        │   │
│  │ - Disagreements │ │ - JSON/CSV      │ │ - Session state │   │
│  │ - Stratified    │ │ - Auto-backup   │ │ - Statistics    │   │
│  └─────────────────┘ └─────────────────┘ └─────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Key Interactive Components

#### 1. Prioritization Queue Widget
```python
# Priority strategies implemented as dropdown options
priority_strategies = {
    'high_disagreement': 'Method Disagreements (score > 0.6)',
    'low_confidence': 'Low Confidence Matches (ensemble score < 0.5)',
    'ground_truth_failures': 'Known Ground Truth Failures',
    'brand_mismatches': 'Potential Brand Mismatches',
    'year_outliers': 'Year Difference > 3',
    'manual_flagged': 'Previously Flagged for Review'
}
```

#### 2. Side-by-Side Comparison Widget
- **Wiki Entry Panel**: Brand, device, year, known FCC ID
- **Candidate Rankings**: Top 10 from each method (hybrid, FAISS, ensemble)
- **Scoring Details**: Individual component scores with explanations
- **Historical Context**: Previous annotations for similar cases

#### 3. Annotation Interface
```python
annotation_options = {
    'match_quality': ['Perfect', 'Good', 'Partial', 'Wrong', 'Uncertain'],
    'confidence': ['High', 'Medium', 'Low'],
    'notes': 'Text field for detailed comments',
    'correct_fcc_id': 'Override field if better match found',
    'skip_reason': ['Insufficient info', 'Too complex', 'Need expert']
}
```

### User Workflow Design

1. **Session Initialization**
   - Load prioritized queue based on selected strategy
   - Resume from last position or start fresh
   - Display progress statistics and estimates

2. **Review Cycle**
   - Present current case with all relevant information
   - Show method rankings and confidence scores
   - Allow annotation with multiple choice + notes
   - Auto-advance or manual navigation

3. **Quality Control**
   - Flag uncertain cases for secondary review
   - Cross-validate against known ground truth
   - Highlight inconsistent annotations

### Data Persistence Strategy

```
annotations/
├── session_state.json          # Current progress, settings
├── annotations.csv             # Main annotation results
├── annotation_details.json     # Rich annotation data
├── reviewer_stats.json         # Per-reviewer statistics
└── backups/
    ├── annotations_YYYYMMDD_HHMMSS.csv
    └── session_backup_YYYYMMDD_HHMMSS.json
```

### Integration with Existing Codebase

- **Direct Import**: `from router_utils import *`
- **Data Loading**: Use existing CSV structures from analysis_data/
- **Embedding Access**: Leverage SimpleEmbeddingCache for similarity calculations
- **Result Comparison**: Call existing reranking functions for live comparison

---

## OPTION B: Web-based Interface

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend (React/Vue)                   │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐   │
│  │ Review Dashboard│ │ Annotation UI   │ │ Admin Panel     │   │
│  │ - Queue view    │ │ - Side-by-side  │ │ - User mgmt     │   │
│  │ - Progress      │ │ - Quick actions │ │ - Export tools  │   │
│  │ - Statistics    │ │ - Bulk edit     │ │ - Quality ctrl  │   │
│  └─────────────────┘ └─────────────────┘ └─────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                      Backend API (Flask/FastAPI)               │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐   │
│  │ Queue Service   │ │ Annotation API  │ │ User Service    │   │
│  │ - Prioritization│ │ - CRUD ops      │ │ - Authentication│   │
│  │ - Filtering     │ │ - Validation    │ │ - Sessions      │   │
│  │ - Assignment    │ │ - Bulk ops      │ │ - Permissions   │   │
│  └─────────────────┘ └─────────────────┘ └─────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                         Database                                │
│  ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐   │
│  │ Wiki Entries    │ │ Annotations     │ │ Users/Sessions  │   │
│  │ - Original data │ │ - Reviews       │ │ - Authentication│   │
│  │ - Candidates    │ │ - Confidence    │ │ - Progress      │   │
│  │ - Scores        │ │ - Notes         │ │ - Statistics    │   │
│  └─────────────────┘ └─────────────────┘ └─────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### RESTful API Design

#### Core Endpoints
```python
# Queue Management
GET  /api/queue/{strategy}          # Get prioritized review queue
POST /api/queue/custom              # Create custom filtered queue
GET  /api/queue/next/{user_id}      # Get next item for user

# Annotation Operations  
GET    /api/annotations/{wiki_id}   # Get existing annotations
POST   /api/annotations            # Create new annotation
PUT    /api/annotations/{id}       # Update annotation
DELETE /api/annotations/{id}       # Delete annotation

# Bulk Operations
POST /api/annotations/bulk         # Bulk annotation create/update
GET  /api/annotations/export       # Export annotations (CSV/JSON)

# Statistics and Progress
GET /api/stats/overview            # System-wide statistics
GET /api/stats/user/{user_id}      # User-specific progress
GET /api/progress/{user_id}        # Current session progress
```

### User Interface Components

#### 1. Review Dashboard
```html
<!-- Prioritization Controls -->
<div class="priority-panel">
  <select id="strategy-selector">
    <option value="high_disagreement">Method Disagreements</option>
    <option value="low_confidence">Low Confidence</option>
    <option value="ground_truth_failures">GT Failures</option>
  </select>
  <input type="range" id="confidence-threshold" min="0" max="1" step="0.1">
  <button id="apply-filters">Update Queue</button>
</div>

<!-- Progress Tracking -->
<div class="progress-panel">
  <div class="progress-bar">
    <div class="completed" style="width: 35%">35% Complete</div>
  </div>
  <div class="stats">
    <span>174/500 Reviewed</span>
    <span>~2.3 hrs remaining</span>
  </div>
</div>
```

#### 2. Side-by-Side Comparison
```html
<div class="comparison-view">
  <!-- Wiki Entry Panel -->
  <div class="wiki-panel">
    <h3>Wiki Entry</h3>
    <div class="wiki-details">
      <span class="brand">Brand: {brand_norm}</span>
      <span class="device">Device: {device_norm}</span>
      <span class="year">Year: {year}</span>
      <span class="known-id">Known FCC ID: {known_fcc_id}</span>
    </div>
  </div>
  
  <!-- Candidate Rankings -->
  <div class="candidates-panel">
    <div class="method-tabs">
      <button class="tab active" data-method="ensemble">Ensemble</button>
      <button class="tab" data-method="hybrid">Hybrid</button>
      <button class="tab" data-method="faiss">FAISS</button>
    </div>
    
    <div class="candidates-list">
      <div class="candidate-item" data-rank="1">
        <span class="rank">1</span>
        <span class="fcc-id">Q87WM54GI</span>
        <span class="score">0.68</span>
        <span class="product">WRT54G Wireless Router</span>
        <span class="firm">Linksys</span>
      </div>
      <!-- More candidates... -->
    </div>
  </div>
</div>
```

#### 3. Annotation Interface
```html
<div class="annotation-panel">
  <form id="annotation-form">
    <!-- Match Quality -->
    <div class="form-group">
      <label>Match Quality:</label>
      <div class="radio-group">
        <input type="radio" name="quality" value="perfect" id="perfect">
        <label for="perfect">Perfect</label>
        <input type="radio" name="quality" value="good" id="good">
        <label for="good">Good</label>
        <input type="radio" name="quality" value="partial" id="partial">
        <label for="partial">Partial</label>
        <input type="radio" name="quality" value="wrong" id="wrong">
        <label for="wrong">Wrong</label>
      </div>
    </div>
    
    <!-- Confidence Level -->
    <div class="form-group">
      <label>Confidence:</label>
      <select name="confidence">
        <option value="high">High</option>
        <option value="medium">Medium</option>
        <option value="low">Low</option>
      </select>
    </div>
    
    <!-- Notes -->
    <div class="form-group">
      <label>Notes:</label>
      <textarea name="notes" placeholder="Detailed comments..."></textarea>
    </div>
    
    <!-- Actions -->
    <div class="form-actions">
      <button type="submit" class="btn-primary">Save & Next</button>
      <button type="button" class="btn-secondary">Skip</button>
      <button type="button" class="btn-flag">Flag for Review</button>
    </div>
  </form>
</div>
```

### Database Schema

```sql
-- Wiki entries and candidates
CREATE TABLE wiki_entries (
    id INTEGER PRIMARY KEY,
    wiki_index INTEGER UNIQUE,
    brand_norm TEXT,
    device_norm TEXT,
    year INTEGER,
    known_fcc_id TEXT,
    dataset_name TEXT
);

CREATE TABLE candidates (
    id INTEGER PRIMARY KEY,
    wiki_id INTEGER REFERENCES wiki_entries(id),
    method TEXT,  -- 'hybrid', 'faiss', 'ensemble'
    rank INTEGER,
    fcc_norm TEXT,
    score REAL,
    is_ground_truth BOOLEAN,
    -- Additional candidate fields...
);

-- Annotations and reviews
CREATE TABLE annotations (
    id INTEGER PRIMARY KEY,
    wiki_id INTEGER REFERENCES wiki_entries(id),
    reviewer_id TEXT,
    match_quality TEXT,  -- 'perfect', 'good', 'partial', 'wrong'
    confidence TEXT,     -- 'high', 'medium', 'low'
    notes TEXT,
    correct_fcc_id TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- User sessions and progress
CREATE TABLE review_sessions (
    id INTEGER PRIMARY KEY,
    user_id TEXT,
    strategy TEXT,
    started_at TIMESTAMP,
    last_activity TIMESTAMP,
    items_reviewed INTEGER DEFAULT 0,
    session_data JSON
);
```

### Data Persistence Strategy

#### Session Management
- **Redis**: For real-time session state and caching
- **PostgreSQL/SQLite**: For persistent annotations and user data
- **File System**: For bulk exports and backups

#### Backup and Recovery
```python
backup_schedule = {
    'annotations': 'Every 30 minutes',
    'session_state': 'Every 5 minutes',  
    'full_database': 'Daily at 2 AM',
    'export_snapshots': 'After each bulk annotation'
}
```

### Integration with Existing Codebase

#### Data Loading Service
```python
class DataLoader:
    def __init__(self, analysis_data_dir="analysis_data"):
        self.analysis_dir = analysis_data_dir
        self.router_utils = router_utils
        
    def load_prioritized_queue(self, strategy, filters=None):
        """Load and prioritize review queue based on strategy"""
        
    def get_candidate_details(self, wiki_index, method):
        """Get detailed candidate information for review"""
        
    def enrich_with_similarity_scores(self, wiki_entry, candidates):
        """Add real-time similarity calculations"""
```

#### API Integration
```python
@app.route('/api/wiki/<int:wiki_index>/candidates')
def get_candidates(wiki_index):
    """Get candidates with live scoring from router_utils"""
    wiki_entry = load_wiki_entry(wiki_index)
    candidates = load_candidates(wiki_index)
    
    # Enrich with live calculations if needed
    enriched = data_loader.enrich_with_similarity_scores(wiki_entry, candidates)
    
    return jsonify(enriched)
```

---

## Comparison and Recommendations

### Option A (Jupyter) Advantages
- **Rapid Development**: Leverage existing notebook ecosystem
- **Rich Visualization**: Immediate access to plots and data analysis
- **Technical Flexibility**: Easy customization for power users
- **Integration**: Seamless with existing router_utils.py
- **Cost**: Lower development and maintenance overhead

### Option A Limitations
- **User Experience**: Less polished than web interface
- **Multi-user**: Limited concurrent user support
- **Mobile**: Not mobile-friendly
- **Scalability**: Performance issues with large datasets

### Option B (Web) Advantages
- **User Experience**: Professional, intuitive interface
- **Multi-user**: Support for multiple simultaneous reviewers
- **Scalability**: Better performance with large datasets
- **Accessibility**: Works across devices and platforms
- **Integration**: Can integrate with external systems

### Option B Limitations  
- **Development Time**: Significantly longer to implement
- **Complexity**: More moving parts and maintenance overhead
- **Cost**: Higher infrastructure and development costs
- **Learning Curve**: May require training for non-technical users

### Recommended Approach

**Start with Option A (Jupyter)** for immediate needs:
1. Implement core prioritization and annotation features
2. Test with small group of domain experts
3. Gather feedback and usage patterns
4. Iterate rapidly based on user needs

**Evolve to Option B (Web)** for production scale:
1. Use lessons learned from Jupyter prototype
2. Implement proven workflows in web interface
3. Add multi-user capabilities and advanced features
4. Deploy for organization-wide use

This phased approach minimizes risk while ensuring the system meets actual user needs efficiently.