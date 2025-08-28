import pandas as pd
import numpy as np
from collections import deque, defaultdict

def calculate_org_level(users_df):
    """
    Calculate organizational level using BFS from top-level managers (managerId = -1)
    
    Parameters:
    -----------
    users_df : pd.DataFrame
        Users metadata with userId and managerId columns
        
    Returns:
    --------
    dict
        Dictionary mapping userId to organizational level
    """
    # Create manager-subordinates mapping
    subordinates = defaultdict(list)
    for _, row in users_df.iterrows():
        manager_id = row['managerId']
        user_id = row['userId']
        if manager_id != -1:  # Has a manager
            subordinates[manager_id].append(user_id)
    
    # BFS to calculate levels
    org_levels = {}
    queue = deque()
    
    # Start with top-level managers (managerId = -1)
    top_managers = users_df[users_df['managerId'] == -1]['userId'].tolist()
    for manager in top_managers:
        queue.append((manager, 0))  # (userId, level)
        org_levels[manager] = 0
    
    # BFS traversal
    while queue:
        current_user, current_level = queue.popleft()
        
        # Add all subordinates to queue with level + 1
        for subordinate in subordinates[current_user]:
            if subordinate not in org_levels:  # Avoid cycles
                org_levels[subordinate] = current_level + 1
                queue.append((subordinate, current_level + 1))
    
    # Handle users not in hierarchy (isolated users)
    for user_id in users_df['userId']:
        if user_id not in org_levels:
            org_levels[user_id] = -1  # Mark as isolated
    
    return org_levels

def get_manager_features(users_df):
    """
    Calculate manager-related features
    
    Parameters:
    -----------
    users_df : pd.DataFrame
        Users metadata
        
    Returns:
    --------
    dict
        Dictionary with manager features for each user
    """
    # Create userId to seniority mapping
    user_seniority_dict = users_df.set_index('userId')['seniority'].to_dict()
    
    # Find who is a manager
    managers = set(users_df['managerId'].unique()) - {-1}
    
    features = {}
    for _, row in users_df.iterrows():
        user_id = row['userId']
        manager_id = row['managerId']
        
        # Is manager flag
        is_manager = user_id in managers
        
        # Manager seniority logic
        if manager_id == -1:
            manager_seniority = row['seniority']  # Use own seniority
        else:
            manager_seniority = user_seniority_dict.get(manager_id, row['seniority'])
        
        features[user_id] = {
            'is_manager': is_manager,
            'manager_seniority': manager_seniority
        }

    return features

def calculate_team_sizes(users_df):
    """
    Calculate total team size recursively (all subordinates under each employee)
    
    Parameters:
    -----------
    users_df : pd.DataFrame
        Users metadata
        
    Returns:
    --------
    dict
        Dictionary mapping userId to total team size (recursive)
    """
    # Build manager -> direct reports mapping
    subordinates = defaultdict(list)
    for _, row in users_df.iterrows():
        manager_id = row['managerId']
        user_id = row['userId']
        if manager_id != -1:
            subordinates[manager_id].append(user_id)
    
    # Recursive function to count all subordinates
    def count_subordinates(user_id, visited=None):
        if visited is None:
            visited = set()
        
        # Avoid cycles
        if user_id in visited:
            return 0
        visited.add(user_id)
        
        # Count direct reports + their subordinates recursively
        total = 0
        for sub_id in subordinates[user_id]:
            total += 1  # Count the direct report
            total += count_subordinates(sub_id, visited.copy())  # Count their team
        
        return total
    
    # Calculate team size for all users
    result = {}
    for user_id in users_df['userId']:
        result[user_id] = count_subordinates(user_id)
    
    return result

def get_department_stats(users_df):
    """
    Calculate department-level statistics
    
    Parameters:
    -----------
    users_df : pd.DataFrame
        Users metadata
        
    Returns:
    --------
    dict
        Dictionary with department features for each user
    """
    dept_stats = users_df.groupby('department').agg({
        'userId': 'count',
        'seniority': 'mean'
    }).rename(columns={'userId': 'dept_size', 'seniority': 'dept_seniority_avg'})
    
    features = {}
    for _, row in users_df.iterrows():
        dept = row['department']
        user_id = row['userId']
        
        features[user_id] = {
            'dept_size': dept_stats.loc[dept, 'dept_size'],
            'dept_seniority_avg': dept_stats.loc[dept, 'dept_seniority_avg']
        }
    
    return features

def get_office_stats(users_df):
    """
    Calculate office location statistics
    
    Parameters:
    -----------
    users_df : pd.DataFrame
        Users metadata
        
    Returns:
    --------
    dict
        Dictionary with office features for each user
    """
    office_stats = users_df.groupby('officeLocation').agg({
        'userId': 'count'
    }).rename(columns={'userId': 'office_size'})
    
    features = {}
    for _, row in users_df.iterrows():
        office = row['officeLocation']
        user_id = row['userId']
        
        features[user_id] = {
            'office_size': office_stats.loc[office, 'office_size']
        }
    
    return features


def add_interaction_stats(users_metadata, apps_metadata, interactions_df):
    """
    Add interaction statistics to user and app metadata

    Parameters:
    -----------
    users_metadata : pd.DataFrame
        Users metadata with userId, managerId columns
    apps_metadata : pd.DataFrame
        Apps metadata with appId column
    interactions_df : pd.DataFrame
        Interactions with userId, appId columns

    Returns:
    --------
    tuple of pd.DataFrame
        (enhanced_users_metadata, enhanced_apps_metadata)
    """
    # Make copies to avoid modifying originals
    users_enhanced = users_metadata.copy()
    apps_enhanced = apps_metadata.copy()

    # User-based statistics
    user_interaction_cnt = interactions_df.groupby('userId').size().to_dict()
    user_unique_apps = interactions_df.groupby('userId')['appId'].nunique().to_dict()

    # Manager-based statistics
    manager_interaction_cnt = interactions_df.groupby(
        'managerId').size().to_dict() if 'managerId' in interactions_df.columns else {}

    # If managerId not in interactions, merge it from users_metadata
    if 'managerId' not in interactions_df.columns:
        interactions_with_mgr = interactions_df.merge(
            users_metadata[['userId', 'managerId']],
            on='userId',
            how='left'
        )
        # Filter out managerId=-1 to ensure users with no manager get 0 interactions
        manager_interaction_cnt = interactions_with_mgr[interactions_with_mgr['managerId'] != -1].groupby(
            'managerId').size().to_dict()

    # App-based statistics - merge with user metadata for department and office info
    interactions_with_users = interactions_df.merge(
        users_metadata[['userId', 'department', 'officeLocation', 'isMachine']],
        on='userId',
        how='left'
    )

    app_interaction_cnt = interactions_df.groupby('appId').size().to_dict()
    app_unique_users = interactions_df.groupby('appId')['userId'].nunique().to_dict()
    app_unique_departments = interactions_with_users.groupby('appId')['department'].nunique().to_dict()
    app_unique_offices = interactions_with_users.groupby('appId')['officeLocation'].nunique().to_dict()

    # Add statistics to users metadata
    users_enhanced['user_interaction_cnt'] = users_enhanced['userId'].map(user_interaction_cnt).fillna(0).astype(int)
    users_enhanced['user_unique_apps'] = users_enhanced['userId'].map(user_unique_apps).fillna(0).astype(int)
    users_enhanced['manager_interaction_cnt'] = users_enhanced['managerId'].map(manager_interaction_cnt).fillna(
        0).astype(int)

    # Add statistics to apps metadata
    apps_enhanced['app_interaction_cnt'] = apps_enhanced['appId'].map(app_interaction_cnt).fillna(0).astype(int)
    apps_enhanced['app_unique_departments'] = apps_enhanced['appId'].map(app_unique_departments).fillna(0).astype(int)
    apps_enhanced['app_unique_offices'] = apps_enhanced['appId'].map(app_unique_offices).fillna(0).astype(int)
    app_machine_users = interactions_with_users[interactions_with_users['isMachine'] == 1].groupby('appId')['userId'].nunique().to_dict()
    apps_enhanced['app_machine_users'] = apps_enhanced['appId'].map(app_machine_users).fillna(0).astype(int)

    return users_enhanced, apps_enhanced

def create_estimated_category_column(apps_metadata, n_clusters=5):
    """
    Create estimated category column by clustering 'other' apps based on existing app features

    Parameters:
    -----------
    apps_metadata : pd.DataFrame
        Apps metadata with appId, category, and interaction statistics columns
    n_clusters : int
        Number of clusters for KMeans (default=5)

    Returns:
    --------
    pd.DataFrame
        Copy of apps_metadata with new 'estimated_category' column
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    # Make a copy to avoid modifying the original dataframe
    apps_updated = apps_metadata.copy()

    # Filter for 'other' category apps only (case insensitive)
    other_apps = apps_updated[apps_updated['category'].str.lower() == 'other'].copy()

    # Initialize estimated_category column with original categories
    apps_updated['estimated_category'] = apps_updated['category'].copy()

    if len(other_apps) > 0:
        # Features for clustering - using existing columns from apps_metadata
        clustering_features = ['app_interaction_cnt', 'app_unique_departments',
                             'app_unique_offices', 'app_machine_users']
        X = other_apps[clustering_features].copy()

        # Handle any potential missing values
        X = X.fillna(0)

        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Apply KMeans clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(X_scaled)

        # Update 'other' apps with numbered cluster names
        for i, (_, row) in enumerate(other_apps.iterrows()):
            app_id = row['appId']
            cluster_id = cluster_labels[i]
            cluster_name = f'cluster_{cluster_id + 1}'  # cluster_1, cluster_2, etc.

            # Update the estimated category for this app
            mask = apps_updated['appId'] == app_id
            apps_updated.loc[mask, 'estimated_category'] = cluster_name

    return apps_updated