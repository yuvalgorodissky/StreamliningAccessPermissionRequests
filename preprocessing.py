import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer, StandardScaler
def fill_missing_from_managers(df, max_iterations=10):
    """
    Iteratively fill missing department and office location using manager hierarchy
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with userId, managerId, department, officeLocation columns
    max_iterations : int
        Maximum number of iterations to perform
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with filled missing values
    """
    df = df.copy()
    
    print("Initial missing values:")
    print(f"Department: {df['department'].isnull().sum()}")
    print(f"Office Location: {df['officeLocation'].isnull().sum()}")
    
    for iteration in range(max_iterations):
        # Update manager dictionary with current state
        manager_dict = df.groupby('userId')[['department', 'officeLocation']].first().to_dict('index')
        
        # Track changes in this iteration
        dept_filled = 0
        office_filled = 0
        
        # Fill department
        mask_dept = df['department'].isnull() & df['managerId'].notna() & (df['managerId'] != -1)
        for idx in df[mask_dept].index:
            manager_id = df.loc[idx, 'managerId']
            if manager_id in manager_dict and pd.notna(manager_dict[manager_id]['department']):
                df.loc[idx, 'department'] = manager_dict[manager_id]['department']
                dept_filled += 1
        
        # Fill office location
        mask_office = df['officeLocation'].isnull() & df['managerId'].notna() & (df['managerId'] != -1)
        for idx in df[mask_office].index:
            manager_id = df.loc[idx, 'managerId']
            if manager_id in manager_dict and pd.notna(manager_dict[manager_id]['officeLocation']):
                df.loc[idx, 'officeLocation'] = manager_dict[manager_id]['officeLocation']
                office_filled += 1
        
        print(f"Iteration {iteration + 1}: Filled {dept_filled} departments, {office_filled} office locations")
        
        # Stop if no changes were made
        if dept_filled == 0 and office_filled == 0:
            break
    
    print(f"\nFinal missing values:")
    print(f"Department: {df['department'].isnull().sum()}")
    print(f"Office Location: {df['officeLocation'].isnull().sum()}")
    
    return df

class PreprocessingPipeline:
    """
    A preprocessing pipeline that fits on training data and applies 
    consistent transformations to new data.
    """
    
    def __init__(self, ordinal_features=None, categorical_features=None, 
                 binary_features=None, numerical_features=None):
        """
        Initialize the preprocessing pipeline.
        
        Parameters:
        -----------
        ordinal_features : list
            List of ordinal feature names (kept as-is, 1-5 scale)
        categorical_features : list  
            List of categorical feature names (for one-hot encoding)
        binary_features : list
            List of binary feature names (mapped to 0/1)
        numerical_features : list
            List of numerical feature names (for scaling)
        """
        self.ordinal_features = ordinal_features or []
        self.categorical_features = categorical_features or []
        self.binary_features = binary_features or []
        self.numerical_features = numerical_features or []
        
        # Storage for fitted parameters
        self.dummy_columns_ = None
        self.binary_mappings_ = {}
        self.scaler_ = None
        self.feature_columns_ = None
    
    def fit(self, df):
        """
        Learn preprocessing parameters from training data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Training dataframe
            
        Returns:
        --------
        self
        """
        # Check which features exist in the dataframe
        ordinal_cols = [col for col in self.ordinal_features if col in df.columns]
        categorical_cols = [col for col in self.categorical_features if col in df.columns]
        binary_cols = [col for col in self.binary_features if col in df.columns]
        numerical_cols = [col for col in self.numerical_features if col in df.columns]
        
        # Learn dummy columns from categorical features
        if categorical_cols:
            df_dummies = pd.get_dummies(df[categorical_cols], 
                                       columns=categorical_cols, 
                                       prefix=categorical_cols)
            self.dummy_columns_ = list(df_dummies.columns)
        
        # Learn binary mappings
        for col in binary_cols:
            unique_vals = df[col].dropna().unique()
            if len(unique_vals) == 2:
                # Map first unique value to 0, second to 1
                self.binary_mappings_[col] = {unique_vals[0]: 0, unique_vals[1]: 1}
        
        # Fit scaler for numerical features
        if numerical_cols:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(df[numerical_cols])
        
        # Store all feature columns that will be in the output
        all_cols = ordinal_cols + binary_cols + numerical_cols
        if self.dummy_columns_:
            all_cols += self.dummy_columns_
        else:
            all_cols += categorical_cols
        self.feature_columns_ = all_cols
        
        return self
    
    def transform(self, df):
        """
        Apply learned preprocessing to data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataframe to transform
            
        Returns:
        --------
        pd.DataFrame
            Transformed dataframe
        """
        df_processed = df.copy()
        
        # Check which features exist
        ordinal_cols = [col for col in self.ordinal_features if col in df.columns]
        categorical_cols = [col for col in self.categorical_features if col in df.columns]
        binary_cols = [col for col in self.binary_features if col in df.columns]
        numerical_cols = [col for col in self.numerical_features if col in df.columns]
        
        # Apply binary mappings
        for col in binary_cols:
            if col in self.binary_mappings_:
                df_processed[col] = df_processed[col].map(self.binary_mappings_[col])
        
        # Create dummy variables for categorical features
        if categorical_cols and self.dummy_columns_:
            # Create dummies for existing categorical columns
            df_dummies = pd.get_dummies(df_processed[categorical_cols], 
                                       columns=categorical_cols, 
                                       prefix=categorical_cols)
            
            # Add all dummy columns from training (missing ones as 0)
            for dummy_col in self.dummy_columns_:
                if dummy_col not in df_dummies.columns:
                    df_dummies[dummy_col] = 0
            
            # Keep only the dummy columns from training
            df_dummies = df_dummies[self.dummy_columns_]
            
            # Drop original categorical columns and add dummies
            df_processed = df_processed.drop(columns=categorical_cols)
            df_processed = pd.concat([df_processed, df_dummies], axis=1)
        
        # Scale numerical features
        if numerical_cols and self.scaler_:
            df_processed[numerical_cols] = self.scaler_.transform(df_processed[numerical_cols])
        
        return df_processed
    
    def fit_transform(self, df):
        """
        Fit the pipeline and transform the data in one step.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Training dataframe
            
        Returns:
        --------
        pd.DataFrame
            Transformed dataframe
        """
        return self.fit(df).transform(df)
