import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df=pd.read_excel("loan.xlsx")
df=df[df["applicant_id"]!="applicant_id"]
print("Dataset Loaded Successfully\n")
print (df.info())
print (df.head())
df["age"]=df["age"].astype(int)
df["applicant_id"]=df["applicant_id"].astype(int)
df['annual_income'] = df['annual_income'].astype(float)
df['loan_amount'] = df['loan_amount'].astype(float)
df['credit_score'] = df['credit_score'].astype(float)
df['num_dependents'] = df['num_dependents'].astype(int)
df['existing_loans_count'] = df['existing_loans_count'].astype(int)
print(df.info())
df["marital_status"]=df['marital_status'].str.lower().str.strip()
df['gender'] = df['gender'].str.lower().str.strip()
df['employment_status'] = df['employment_status'].str.lower().str.strip()

df['loan_approved'] = df['loan_approved'].map({1: 'Yes', 0: 'No'})
print(df.info())
df.fillna({
    'credit_score': df['credit_score'].median(),
    'annual_income': df['annual_income'].median()
}, inplace=True)
print(df.head(20))
# Loan to Income Ratio
df['loan_income_ratio'] = df['loan_amount'] / df['annual_income']

# Risk Score
df['risk_score'] = (
    df['existing_loans_count'] * 2 +
    df['num_dependents'] +
    (700 - df['credit_score'])/100
)

# Age Group
df['age_group'] = pd.cut(df['age'],
                         bins=[18,30,45,60,100],
                         labels=['Young','Adult','Mid-age','Senior'])

print("\nFeature Engineering Done")
print(df[['loan_income_ratio','risk_score','age_group']].head())
print("\n========= DATA INSIGHTS =========")


approval_rate = df['loan_approved'].value_counts(normalize=True)*100
print("\nLoan Approval Rate (%)")
print(approval_rate)


print("\nAverage Income by Approval")
print(df.groupby('loan_approved')['annual_income'].mean())


print("\nCredit Score Impact")
print(df.groupby('loan_approved')['credit_score'].mean())

print("\nEmployment Status vs Approval")
print(pd.crosstab(df['employment_status'], df['loan_approved']))

print("\nExisting Loans Impact")
print(pd.crosstab(df['existing_loans_count'], df['loan_approved']))
df['debt_to_income'] = (df['loan_amount'] + df['existing_loans_count']*50000) / df['annual_income']
df['estimated_emi'] = df['loan_amount'] / 36
df['emi_income_ratio'] = df['estimated_emi'] / (df['annual_income']/12)
df['credit_category'] = pd.cut(df['credit_score'],
                              bins=[300,600,700,800,900],
                              labels=['Poor','Average','Good','Excellent'])
df['stability_score'] = (
    df['credit_score']/100 +
    df['employment_status'].map({'employed':2,'self-employed':1,'unemployed':0}) -
    df['existing_loans_count']
)
df['family_burden'] = df['num_dependents'] / (df['annual_income']/100000)
df['risk_category'] = pd.cut(df['loan_income_ratio'],
                            bins=[0,0.2,0.4,0.6,1],
                            labels=['Low','Medium','High','Very High'])

df['loan_approved'].value_counts().plot(kind='bar')
plt.title("Loan Approval Count")
plt.show()
plt.hist(df['credit_score'])
plt.title("Credit Score Distribution")
plt.show()

plt.scatter(df['annual_income'], df['loan_amount'])
plt.title("Income vs Loan Amount")
plt.xlabel("Income")
plt.ylabel("Loan Amount")
plt.show()


pd.crosstab(df['employment_status'], df['loan_approved']).plot(kind='bar')
plt.title("Employment Status vs Loan Approval")
plt.show()
df.to_excel("project2.xlsx")