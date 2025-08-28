# Streamlining Access Permission Requests - Data Science Project

A comprehensive machine learning analysis for predicting organizational access permission approvals. This project analyzes 116,063 user-application permission requests to build predictive models that can streamline approval processes and identify patterns in organizational access behavior.

## 📊 Project Overview

This data science assignment analyzes organizational access permission patterns to predict whether a user's application access request will be approved or denied. The project includes comprehensive exploratory data analysis, feature engineering, and machine learning model development using organizational hierarchy, user metadata, and interaction patterns.

### Key Statistics
- **116,063** total user-application combinations analyzed  
- **31,786** non-"other" category requests
- **84,277** "other" category requests requiring clustering analysis
- **Final Model Accuracy**: ~85.8% with excellent prediction performance
- **Features Used**: 90 selected features from comprehensive feature engineering

## 🎯 Problem Statement & Business Value

Organizations need efficient ways to:
- **Automate routine permission decisions** to reduce administrative overhead
- **Identify security risks** through anomalous access patterns
- **Understand departmental specializations** and optimize approval workflows  
- **Predict approval likelihood** to streamline user experience
- **Balance security** with operational efficiency

## 📋 Dataset Structure

### Core Datasets
1. **`users_metadata.csv`** - User organizational information
   - `userId`: Unique identifier
   - `department`: User department (missing values handled via manager hierarchy)
   - `officeLocation`: Physical location (missing values handled via manager hierarchy)  
   - `managerId`: Direct manager (-1 for top-level)
   - `isMachine`: Binary flag for machine accounts
   - `seniority`: Experience level (1-5 ordinal scale)

2. **`apps_metadata.csv`** - Application information
   - `appId`: Unique application identifier
   - `category`: Application type (analytics, CRM, Security, other, etc.)

3. **`interactions.csv`** - Permission request records
   - `userId`: Requesting user
   - `appId`: Target application  
   - `permission`: Approval decision (1=approved, 0=denied)

4. **`submission.csv`** - Test dataset for final predictions

## 🔍 Analysis Workflow & Methodology

### Phase 1: Data Loading & Preprocessing (`preprocessing.py`)
- **Missing Value Imputation**: Iterative hierarchy-based filling using manager relationships
- **Data Quality Assessment**: Comprehensive statistics and data type validation
- **Preprocessing Pipeline**: Scalable transformation system for consistent train/test processing

```python
# Example: Fill missing values using manager hierarchy
users_filled = fill_missing_from_managers(users_df, max_iterations=10)
```

### Phase 2: Exploratory Data Analysis (EDA)
#### Statistical Analysis
- **Distribution Analysis**: Department, office, seniority, and category distributions
- **Approval Rate Analysis**: Cross-tabulation by organizational dimensions
- **Variable Importance**: Cramér's V for categorical, Spearman for ordinal variables

#### Key Findings from EDA:
1. **Department Specialization Patterns**: Different departments show distinct preferences for specific application categories with correlation to approval rates
2. **"Other" Category Complexity**: 84,277 requests in "other" category required clustering analysis to identify hidden patterns
3. **Hierarchical Influence**: Manager seniority and organizational level strongly predict approval likelihood

### Phase 3: Advanced Feature Engineering (`utils.py`)
#### Organizational Hierarchy Features
```python
# Breadth-First Search for organizational levels
org_levels = calculate_org_level(users_df)

# Recursive team size calculation
team_sizes = calculate_team_sizes(users_df)

# Manager-related features
manager_features = get_manager_features(users_df)
```

#### Interaction Statistics
- **User-level**: `user_interaction_cnt`, `user_unique_apps`
- **Manager-level**: `manager_interaction_cnt` 
- **Application-level**: `app_interaction_cnt`, `app_unique_departments`, `app_unique_offices`, `app_machine_users`

#### Advanced Analytics
- **K-Means Clustering**: Converted "other" category apps into 5 meaningful clusters (`estimated_category`)
- **Department Statistics**: `dept_size`, `dept_seniority_avg`
- **Office Analytics**: `office_size` and cross-location patterns

### Phase 4: Model Development & Selection
#### Feature Selection Strategy
- **Combined Approach**: Random Forest importance + Mutual Information scores
- **Top 90 Features**: Selected from comprehensive 150+ feature set
- **Feature Categories**:
  - **Categorical**: `department`, `officeLocation`, `category`, `estimated_category`
  - **Binary**: `isMachine`, `is_manager`  
  - **Ordinal**: `org_level`, `manager_seniority`, `seniority`
  - **Numerical**: All interaction statistics and organizational metrics

#### Model Comparison & Results
| Model | Cross-Validation Accuracy | Test Accuracy | F1-Score | Precision | Recall | Notes |
|-------|---------------------------|---------------|----------|-----------|---------|-------|
| **XGBoost** | **85.6% ± 0.21%** | **85.8%** | **0.861** | **0.845** | **0.879** | **Best performer** |
| Random Forest | 80.7% ± 0.25% | 81.2% | 0.815 | 0.801 | 0.830 | Strong tree-based baseline |
| MLP (Neural Net) | 80.1% ± 0.35% | 81.7% | 0.817 | 0.820 | 0.814 | Deep learning approach |

#### Model Performance Analysis
- **XGBoost Best Performance**: 85.8% accuracy with high recall (87.9%) for approval detection
- **ROC-AUC Score**: 0.9339 indicating excellent discriminative ability
- **Training Efficiency**: XGBoost (49.5s) vs Random Forest (158.6s) vs MLP (varies)
- **Cross-validation Stability**: Low standard deviation (±0.21%) shows robust generalization

### Phase 5: Model Insights & Error Analysis
#### Key Predictive Features (Top 15)
1. Historical interaction patterns
2. Organizational level and hierarchy position
3. Department-application category alignment
4. Manager seniority and approval patterns
5. Team size and management scope
6. Cross-departmental application usage
7. Machine vs. human account patterns

#### Error Analysis Insights
- **Systematic Uncertainty**: Equal false positive/negative rates suggest need for temporal features
- **Department-Category Misalignment**: Higher error rates when requests don't match departmental specialization
- **Approval Boundary Cases**: Moderate confidence predictions (0.4-0.6) show highest error rates

## 🚀 How to Run the Project

### Prerequisites
```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost jupyter
```

### Complete Analysis
```bash
# Run the full notebook
jupyter notebook exercise.ipynb
```

### Individual Components

#### 1. Data Preprocessing
```python
from preprocessing import PreprocessingPipeline, fill_missing_from_managers

# Load and clean data
users_df = pd.read_csv('users_metadata.csv')
users_filled = fill_missing_from_managers(users_df)

# Apply preprocessing pipeline
pipeline = PreprocessingPipeline(
    categorical_features=['department', 'officeLocation', 'category'],
    binary_features=['isMachine', 'is_manager'],
    ordinal_features=['seniority', 'org_level'],
    numerical_features=['user_interaction_cnt', 'dept_size']
)
X_processed = pipeline.fit_transform(training_data)
```

#### 2. Feature Engineering
```python
from utils import calculate_org_level, add_interaction_stats, create_estimated_category_column

# Organizational features
org_levels = calculate_org_level(users_df)
team_sizes = calculate_team_sizes(users_df) 

# Enhanced datasets with interaction statistics
users_enhanced, apps_enhanced = add_interaction_stats(users_df, apps_df, interactions_df)

# Cluster "other" category applications
apps_clustered = create_estimated_category_column(apps_enhanced, n_clusters=5)
```

#### 3. Model Training & Prediction
```python
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

# Grid search with cross-validation
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [6, 8, 10],
    'learning_rate': [0.01, 0.1, 0.2]
}

xgb = XGBClassifier(random_state=42)
grid_search = GridSearchCV(xgb, param_grid, cv=StratifiedKFold(5), scoring='accuracy')
grid_search.fit(X_train, y_train)

# Generate predictions
predictions = grid_search.best_estimator_.predict(X_test)
```

## 📈 Key Business Insights

### 1. Department Specialization Discovery
- **Finding**: Departments exhibit distinct application category preferences with 15-25% higher approval rates for specialized requests
- **Business Impact**: Route requests to appropriate departments based on historical patterns

### 2. Hierarchical Approval Patterns  
- **Finding**: Manager seniority and organizational level are top-5 predictive features
- **Business Impact**: Implement tiered approval workflows based on organizational structure

### 3. "Other" Category Optimization
- **Finding**: 72% of "other" requests could be recategorized into 5 meaningful clusters
- **Business Impact**: Improve application categorization to reduce ambiguous requests

### 4. Balanced Security Model
- **Finding**: Model shows no bias toward approval/denial (equal error rates)  
- **Business Impact**: Maintains security standards while enabling operational efficiency

## 📁 Project Structure
```
StreamliningAccessPermissionRequests/
├── README.md                    # This comprehensive guide
├── exercise.ipynb              # Complete analysis notebook (33K+ tokens)
├── preprocessing.py            # Data cleaning and preprocessing utilities  
├── utils.py                    # Feature engineering and analytical functions
├── users_metadata.csv          # User organizational data
├── apps_metadata.csv           # Application metadata
├── interactions.csv            # Historical permission requests (training)
├── submission.csv              # Test dataset for predictions
└── submission_predictions.csv   # Final model predictions
```

## 🔧 Technical Implementation Details

### Preprocessing Pipeline Features
- **Iterative Missing Value Imputation**: Uses organizational hierarchy to fill gaps
- **Scalable Transformation System**: Consistent preprocessing for train/test data
- **Feature Type Detection**: Automatic handling of categorical, binary, ordinal, and numerical features

### Advanced Analytics
- **Hierarchical Analysis**: BFS traversal for organizational level calculation
- **Clustering Integration**: K-means for "other" category disambiguation  
- **Cross-validation Strategy**: Stratified 5-fold for robust model evaluation
- **Feature Selection**: Multi-method approach combining tree-based and information-theoretic measures

### Model Optimization
- **Grid Search**: Comprehensive hyperparameter tuning
- **Threshold Tuning**: Balance security requirements with operational efficiency
- **Error Analysis**: Systematic evaluation of prediction boundaries and failure modes

## 📊 Results Summary

| Metric | Value | Interpretation |
|--------|--------|----------------|
| **Model Accuracy** | 85.8% | Excellent predictive performance |
| **Precision** | 84.5% | High approval prediction accuracy |  
| **Recall** | 87.9% | Superior actual approval detection rate |
| **ROC-AUC Score** | 0.934 | Outstanding discriminative ability |
| **F1-Score** | 0.861 | Balanced precision-recall performance |
| **Feature Count** | 90 | Optimal balance of complexity/performance |
| **Cross-validation Stability** | ±0.21% | Highly robust, generalizable model |

## 🎯 Business Recommendations

1. **Implement Automated Pre-screening**: Use model for initial approval likelihood assessment
2. **Optimize Department Routing**: Leverage specialization patterns for efficient workflows  
3. **Enhance Application Categorization**: Apply clustering insights to reduce "other" category volume
4. **Develop Hierarchical Workflows**: Use organizational insights for tiered approval processes
5. **Monitor Temporal Patterns**: Collect request timing data to improve decision boundaries

## 📄 Project Context

This project represents a comprehensive data science approach to organizational access management, demonstrating:
- **Advanced Feature Engineering**: Hierarchical, statistical, and interaction-based features
- **Methodological Rigor**: Cross-validation, multiple model comparison, error analysis
- **Business Relevance**: Actionable insights for operational improvement
- **Technical Excellence**: Scalable, reproducible analytical pipeline

---

**Note**: This is a data science assignment demonstrating end-to-end machine learning workflow for organizational access permission prediction using real-world complexity scenarios including missing data, categorical clustering, and hierarchical organizational structures.