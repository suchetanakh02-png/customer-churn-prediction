import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Check data
print(df.head())
print(df.info())

# Data cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
print(df.info())
df.dropna(inplace=True)
print(df.info())
df['Churn'] = df['Churn'].map({'Yes':1, 'No':0})

# Data analysis (EDA)
print(df['Churn'].head())
print(df['Churn'].value_counts())
print(pd.crosstab(df['gender'], df['Churn']))
print(pd.crosstab(df['Contract'], df['Churn']))
print(df.groupby('Churn')['MonthlyCharges'].mean())

# Save cleaned data
df.to_csv("cleaned_churn_data.csv", index=False)

df = pd.get_dummies(df, drop_first=True)

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(accuracy_score(y_test, y_pred))

from sklearn.metrics import confusion_matrix

print(confusion_matrix(y_test, y_pred))