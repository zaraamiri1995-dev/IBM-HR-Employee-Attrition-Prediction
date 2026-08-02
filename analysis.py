#Data Preprocessing
#Importin the Labraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    confusion_matrix, classification_report
)

#Importing the Dataset

dataset = pd.read_csv('WA_Fn-UseC_-HR-Employee-Attrition.csv')

#Data Understandig
# Calculate dimensions

rows, cols = dataset.shape
total_cells = rows * cols

print(f"Total Rows : {rows}")
print(f"Total Columns : {cols}")
print(f"Total Data Cells: {total_cells}")

#Inspect raw data type count

dtype_counts = dataset.dtypes.value_counts()
print(f"Data type counts : {dtype_counts}")

# statistic values of each numeric column
summary = dataset.describe()
# statistic values of each categorical columns
summary_categorical = dataset.describe(include=['O'])

# number of missing values of each column
dataset.isna().sum()

# Target variable frequency and percentage distribution
target_counts = dataset['Attrition'].value_counts()
target_pct = dataset['Attrition'].value_counts(normalize=True) * 100


target_summary = pd.DataFrame({
    'Count': target_counts,
    'Percentage (%)': target_pct.round(2)
})

print(f"TARGET VARIABLE (Attrition) DISTRIBUTION: {target_summary}")

#Plot histograms for all relevant numerical features
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})

#Automatically detect all numerical variables
numeric_cols = dataset.select_dtypes(include=[np.number]).columns.tolist()

print(f"Total numerical variables detected: {len(numeric_cols)}")
print(f"Numerical Columns: {numeric_cols}\n")

#Loop through each numerical variable
for col in numeric_cols:
    # Calculate statistics
    col_mean = dataset[col].mean()
    col_median = dataset[col].median()
    plt.figure(figsize=(10, 6), dpi=100)
    
    #Draw histogram using Seaborn
    sns.histplot(
        data=dataset, 
        x=col, 
        kde=True, 
        bins='auto', 
        color='#2b5c8f', 
        edgecolor='black', 
        alpha=0.6
    )
    
    #Display mean and median with vertical lines
    plt.axvline(
        col_mean, 
        color='#e74c3c', 
        linestyle='--', 
        linewidth=2.5, 
        label=f'Mean: {col_mean:.2f}'
    )
    plt.axvline(
        col_median, 
        color='#2ecc71', 
        linestyle='-', 
        linewidth=2.5, 
        label=f'Median: {col_median:.2f}'
    )
    
    #Appropriate titles and axis labels
    plt.xlabel(col, fontsize=12, fontweight='bold', labelpad=10)
    plt.ylabel('Employee Count / Frequency', fontsize=12, fontweight='bold', labelpad=10)
    
    plt.legend(fontsize=11, frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    plt.show()

#boxplot for numerical features

# Set theme and font
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# Define the statistically selected continuous / wide-range numerical variables
selected_vars = [
    'Age', 'MonthlyIncome', 'DailyRate', 'MonthlyRate', 'HourlyRate',
    'PercentSalaryHike', 'TotalWorkingYears', 'YearsAtCompany',
    'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager',
    'DistanceFromHome'
]

# Set up a 4x3 subplot grid
fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(18, 16), dpi=100)
axes = axes.flatten()

box_color = '#3498db'

# Plot each selected variable
for i, var in enumerate(selected_vars):
    sns.boxplot(
        data=dataset,
        x=var,
        ax=axes[i],
        color=box_color,
        fliersize=4,
        flierprops=dict(marker='o', markerfacecolor='#e74c3c', markeredgecolor='none', alpha=0.7),
        linewidth=1.5
    )
    
    # Calculate statistics for annotation
    median_val = dataset[var].median()
    iqr_val = dataset[var].quantile(0.75) - dataset[var].quantile(0.25)
    
    axes[i].set_title(f'Boxplot of {var}', fontweight='bold', pad=10)
    axes[i].set_xlabel(f'{var} (Median: {median_val:.1f}, IQR: {iqr_val:.1f})', fontweight='bold')
    axes[i].set_ylabel('')

plt.suptitle('Data Understanding: Boxplot Analysis of Continuous & High-Variability Variables', fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.show()

# Countplots for categorical attributes
cat_features = ['BusinessTravel', 'Department', 'EducationField', 'Gender', 'JobRole', 'MaritalStatus', 'OverTime']

plt.figure(figsize=(16, 12))
for i, col in enumerate(cat_features, 1):
    plt.subplot(3, 3, i)
    sns.countplot(data=dataset, x=col, palette='Set3', order=dataset[col].value_counts().index)
    plt.title(f'Countplot: {col}', fontsize=10)
    plt.xticks(rotation=45 if dataset[col].nunique() > 3 else 0, ha='right')
    plt.xlabel('')
    plt.ylabel('Count')
plt.tight_layout()
plt.show()

# Compute Pearson correlation matrix for numerical features

plt.figure(figsize=(14, 12))

corr_matrix = dataset[numeric_cols].corr()

# Mask upper triangle
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=False,
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title('Pearson Correlation Heatmap (Numerical Features)', fontsize=14)
plt.tight_layout()
plt.show()
high_corr = []

for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) >= 0.6:
            high_corr.append((
                corr_matrix.columns[i],
                corr_matrix.columns[j],
                corr_matrix.iloc[i, j]
            ))

high_corr_df = pd.DataFrame(
    high_corr,
    columns=['Feature 1', 'Feature 2', 'Pearson r']
).sort_values(by='Pearson r', ascending=False)

print("--- HIGH MULTICOLLINEARITY PAIRS (|r| >= 0.6) ---")
print(high_corr_df.to_string(index=False))

# Correlation of numerical features with the target variable (Attrition)

# Create a copy of the dataset
target_df = dataset.copy()

# Convert Attrition into a binary numerical variable
# Yes = 1 (Employee Left), No = 0 (Employee Stayed)
target_df['Target_Numeric'] = target_df['Attrition'].map({
    'Yes': 1,
    'No': 0
})

# Calculate Point-Biserial (Pearson) correlation between numerical variables and Attrition
target_corr = (
    target_df[numeric_cols]
    .corrwith(target_df['Target_Numeric'])
    .sort_values()
)

# Plot correlation coefficients
plt.figure(figsize=(9, 8))

colors = ['crimson' if value > 0 else 'steelblue' for value in target_corr]

target_corr.plot(
    kind='barh',
    color=colors,
    edgecolor='black'
)

plt.title('Correlation of Numerical Features with Attrition', fontsize=14)
plt.xlabel('Pearson Correlation Coefficient')
plt.ylabel('Numerical Features')

plt.grid(axis='x', linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show()

# Display correlation values
target_corr_df = target_corr.reset_index()
target_corr_df.columns = ['Feature', 'Correlation with Attrition']

print("\n--- CORRELATION OF NUMERICAL FEATURES WITH ATTRITION ---")
print(target_corr_df.to_string(index=False))

# Crosstab analysis with Chi-Square Test of Independence

from scipy.stats import chi2_contingency

chi2_results = []

for col in cat_features:

    # Frequency table
    ct = pd.crosstab(dataset[col], dataset['Attrition'])

    # Percentage table
    ct_pct = pd.crosstab(
        dataset[col],
        dataset['Attrition'],
        normalize='index'
    ) * 100

    # Chi-Square Test
    chi2, p_value, dof, expected = chi2_contingency(ct)

    chi2_results.append({
        'Feature': col,
        'Chi-Square': round(chi2, 3),
        'p-value': round(p_value, 5)
    })

    print(f"\n========== {col} ==========")

    combined = pd.concat(
        [ct, ct_pct.round(2).add_suffix(' (%)')],
        axis=1
    )

    print(combined)

# Summary table

chi2_df = pd.DataFrame(chi2_results).sort_values('p-value')

print("\n===== CHI-SQUARE TEST RESULTS =====")
print(chi2_df.to_string(index=False))
# Countplots of categorical features by Attrition (All in one figure)

sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(3, 3, figsize=(18, 14), dpi=100)
axes = axes.flatten()

for i, col in enumerate(cat_features):

    sns.countplot(
        data=dataset,
        x=col,
        hue='Attrition',
        palette='Set2',
        ax=axes[i]
    )

    axes[i].set_title(col, fontweight='bold')
    axes[i].set_xlabel('')
    axes[i].set_ylabel('Count')

    if dataset[col].nunique() > 3:
        axes[i].tick_params(axis='x', rotation=30)

#Removing 2 empty 
for j in range(len(cat_features), len(axes)):
    fig.delaxes(axes[j])

plt.suptitle(
    'Distribution of Categorical Features by Attrition',
    fontsize=16,
    fontweight='bold'
)

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.show()


# 1. Audit and remove duplicate records (if any)
duplicate_count = dataset.duplicated().sum()
print(f"Number of duplicate records identified: {duplicate_count}")

if duplicate_count > 0:
    df = dataset.drop_duplicates()
    print("Duplicates successfully removed.")

# 2. Define non-informative, constant, and identifier columns to remove
cols_to_remove = ['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber']

# 3. Drop specified columns
dataset_cleaned = dataset.drop(columns=cols_to_remove)

# 4. Display dimensionality transformation
print(f"\nOriginal Dataset Shape: {dataset.shape[0]} rows x {dataset.shape[1]} columns")
print(f"Cleaned Dataset Shape:  {dataset_cleaned.shape[0]} rows x {dataset_cleaned.shape[1]} columns")
print(f"Successfully removed {len(cols_to_remove)} non-informative columns: {cols_to_remove}")

# Step 3.2: Categorical Feature Encoding

# Create a working copy for encoding
dataset_encoded = dataset_cleaned.copy()

# 1. Encode Target Variable (Attrition: Yes = 1, No = 0)
dataset_encoded['Attrition'] = dataset_encoded['Attrition'].map({'Yes': 1, 'No': 0})

# 2. Encode Binary Categorical Features (0/1 mapping)
dataset_encoded['OverTime'] = dataset_encoded['OverTime'].map({'Yes': 1, 'No': 0})
dataset_encoded['Gender'] = dataset_encoded['Gender'].map({'Male': 1, 'Female': 0})

# 3. Define nominal multi-class categorical features for One-Hot Encoding
nominal_cols = ['BusinessTravel', 'Department', 'EducationField', 'JobRole', 'MaritalStatus']

# 4. Apply One-Hot Encoding with dummy variable trap prevention (drop_first=True)
dataset_encoded = pd.get_dummies(
    dataset_encoded,
    columns=nominal_cols,
    drop_first=True,
    dtype=int
)

# Display encoding results summary
print("===== CATEGORICAL ENCODING COMPLETED =====")
print(f"Shape before encoding: {dataset_cleaned.shape[0]} rows x {dataset_cleaned.shape[1]} columns")
print(f"Shape after encoding:  {dataset_encoded.shape[0]} rows x {dataset_encoded.shape[1]} columns")
print(f"Total features created: {dataset_encoded.shape[1]}")

# Step 3.3: Feature-Target Separation and Stratified Train/Test Partitioning

from sklearn.model_selection import train_test_split

# Separate features and target
X = dataset_encoded.drop('Attrition', axis=1)
y = dataset_encoded['Attrition']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

#Numerical Feature Scaling (Standardization)

from sklearn.preprocessing import StandardScaler

# Numerical features to be standardized
scale_cols = [
    'Age', 'DailyRate', 'DistanceFromHome', 'Education',
    'EnvironmentSatisfaction', 'HourlyRate', 'JobInvolvement',
    'JobLevel', 'JobSatisfaction', 'MonthlyIncome', 'MonthlyRate',
    'NumCompaniesWorked', 'PercentSalaryHike', 'PerformanceRating',
    'RelationshipSatisfaction', 'StockOptionLevel',
    'TotalWorkingYears', 'TrainingTimesLastYear',
    'WorkLifeBalance', 'YearsAtCompany',
    'YearsInCurrentRole', 'YearsSinceLastPromotion',
    'YearsWithCurrManager'
]

# Standardization
scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[scale_cols] = scaler.fit_transform(X_train[scale_cols])
X_test_scaled[scale_cols] = scaler.transform(X_test[scale_cols])

print("Training set:", X_train_scaled.shape)
print("Testing set:", X_test_scaled.shape)

#Modeling
# LOGISTIC REGRESSION MODEL



# 1. Fitting Logistic Regression to the Training set
classifier_log = LogisticRegression(random_state=42)
classifier_log.fit(X_train_scaled, y_train)

# 2. Predicting the Test set results
y_pred_log = classifier_log.predict(X_test_scaled)

# 3. Calculating Evaluation Metrics
accuracy_log = accuracy_score(y_test, y_pred_log)
precision_log = precision_score(y_test, y_pred_log)
recall_log = recall_score(y_test, y_pred_log)
f1_log = f1_score(y_test, y_pred_log)

print("===== LOGISTIC REGRESSION METRICS =====")
print(f"Accuracy  : {accuracy_log:.4f}")
print(f"Precision : {precision_log:.4f}")
print(f"Recall    : {recall_log:.4f}")
print(f"F1-Score  : {f1_log:.4f}")

# 4. Displaying the Classification Report
print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred_log, target_names=['Retained (0)', 'Departed (1)']))

# 5. Making the Confusion Matrix
cm_log = confusion_matrix(y_test, y_pred_log)
print("===== CONFUSION MATRIX =====")
print(cm_log)


# DECISION TREE CLASSIFIER MODEL



# 1. Fitting Decision Tree Classifier to the Training set
classifier_dt = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
classifier_dt.fit(X_train_scaled, y_train)

# 2. Predicting the Test set results
y_pred_dt = classifier_dt.predict(X_test_scaled)

# 3. Calculating Evaluation Metrics
accuracy_dt = accuracy_score(y_test, y_pred_dt)
precision_dt = precision_score(y_test, y_pred_dt)
recall_dt = recall_score(y_test, y_pred_dt)
f1_dt = f1_score(y_test, y_pred_dt)

print("===== DECISION TREE METRICS =====")
print(f"Accuracy  : {accuracy_dt:.4f}")
print(f"Precision : {precision_dt:.4f}")
print(f"Recall    : {recall_dt:.4f}")
print(f"F1-Score  : {f1_dt:.4f}")

# 4. Displaying the Classification Report
print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred_dt, target_names=['Retained (0)', 'Departed (1)']))

# 5. Making the Confusion Matrix
cm_dt = confusion_matrix(y_test, y_pred_dt)
print("===== CONFUSION MATRIX =====")
print(cm_dt)

# 6. Plotting the Decision Tree
plt.figure(figsize=(16, 10), dpi=100)
tree.plot_tree(
    classifier_dt, 
    feature_names=X_train.columns, 
    class_names=['Retained (0)', 'Departed (1)'], 
    filled=True
)
plt.title('Decision Tree Visualization (max_depth = 3)', fontsize=14, fontweight='bold')
plt.show()

# STEP 5: EVALUATION - COMPARATIVE MODEL ANALYSIS


# 1. Construct Model Comparison Table using Actual Results
comparison_data = {
    'Model Algorithm': ['Logistic Regression', 'Decision Tree (Gini, max_depth=3)'],
    'Accuracy': [0.8639, 0.8333],
    'Precision': [0.6400, 0.4545],
    'Recall': [0.3404, 0.2128],
    'F1-Score': [0.4444, 0.2899],
    'True Negatives (TN)': [238, 235],
    'False Positives (FP)': [9, 12],
    'False Negatives (FN)': [31, 37],
    'True Positives (TP)': [16, 10]
}

comparison_df = pd.DataFrame(comparison_data)

print("================ STEP 5: MODEL EVALUATION SUMMARY TABLE ================")
print(comparison_df.to_string(index=False))
print("=======================================================================")

# 2. Side-by-Side Metrics Comparison Bar Chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
log_metrics = [0.8639, 0.6400, 0.3404, 0.4444]
dt_metrics = [0.8333, 0.4545, 0.2128, 0.2899]

x = np.arange(len(metrics))
width = 0.35

plt.figure(figsize=(10, 6), dpi=100)
plt.bar(x - width/2, log_metrics, width, label='Logistic Regression', color='#2b5c8f')
plt.bar(x + width/2, dt_metrics, width, label='Decision Tree (Gini)', color='#e74c3c')

plt.xlabel('Evaluation Metrics', fontweight='bold', labelpad=10)
plt.ylabel('Score (0.0 - 1.0)', fontweight='bold', labelpad=10)
plt.title('Step 5 Evaluation: Supervised Model Performance Comparison', fontweight='bold', pad=12)
plt.xticks(x, metrics, fontweight='bold')
plt.ylim(0, 1.0)
plt.legend(frameon=True, facecolor='white', framealpha=0.9)

# Annotate numerical values on top of bars
for i in range(len(metrics)):
    plt.text(i - width/2, log_metrics[i] + 0.02, f"{log_metrics[i]:.4f}", ha='center', fontsize=10, fontweight='bold')
    plt.text(i + width/2, dt_metrics[i] + 0.02, f"{dt_metrics[i]:.4f}", ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.show()

# 3. Side-by-Side Confusion Matrices Comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=100)

# Logistic Regression Confusion Matrix
sns.heatmap([[238, 9], [31, 16]], annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[0],
            xticklabels=['Predicted Retained (0)', 'Predicted Departed (1)'],
            yticklabels=['Actual Retained (0)', 'Actual Departed (1)'])
axes[0].set_title('Logistic Regression Confusion Matrix', fontweight='bold')
axes[0].set_ylabel('True Label', fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontweight='bold')

# Decision Tree Confusion Matrix
sns.heatmap([[235, 12], [37, 10]], annot=True, fmt='d', cmap='Oranges', cbar=False, ax=axes[1],
            xticklabels=['Predicted Retained (0)', 'Predicted Departed (1)'],
            yticklabels=['Actual Retained (0)', 'Actual Departed (1)'])
axes[1].set_title('Decision Tree (Gini) Confusion Matrix', fontweight='bold')
axes[1].set_ylabel('True Label', fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontweight='bold')

plt.suptitle('Step 5 Evaluation: Confusion Matrices Comparison', fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()