import pandas as pd

demo = pd.read_csv("telecom_demographics.csv")
usage = pd.read_csv("telecom_usage.csv")

df = demo.merge(usage, on="customer_id", validate="one_to_one")

print("\nNUMERICAL FEATURE SUMMARY")
print(df.select_dtypes(include="number").drop(
    columns=["customer_id"], errors="ignore"
).describe().round(2).to_string())

print("\nCATEGORICAL FEATURE VALUES")
for col in df.select_dtypes(include=["object", "str"]).columns:
    print(f"\n{col}:")
    print(df[col].value_counts().head(20).to_string())

print("\nTARGET RELATIONSHIPS")
for col in ["calls_made", "sms_sent", "data_used", "age",
            "estimated_salary", "num_dependents"]:
    print(f"\n{col} by churn:")
    print(df.groupby("churn")[col].mean().round(2).to_string())
