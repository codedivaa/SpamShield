import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================
# LOAD DATASET
# =====================================

try:
    df = pd.read_csv("data/spam.csv", encoding="latin-1")
except FileNotFoundError:
    print("❌ spam.csv not found!")
    exit()

# Keep useful columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['label', 'message']

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove missing values
df.dropna(inplace=True)

# =====================================
# DATASET OVERVIEW
# =====================================

def dataset_overview():

    print("\n" + "="*50)
    print("📊 DATASET OVERVIEW")
    print("="*50)

    print(f"📄 Total Messages     : {len(df):,}")
    print(f"📑 Total Columns      : {df.shape[1]}")
    print(f"📐 Dataset Shape      : {df.shape}")
    print(f"❌ Missing Values     : {df.isnull().sum().sum()}")
    print(f"🔁 Duplicate Rows     : {df.duplicated().sum()}")

    memory = df.memory_usage(deep=True).sum()/1024**2
    print(f"💾 Memory Usage       : {memory:.2f} MB")

    print("\nColumn Names")
    print("-"*50)
    print(df.columns.tolist())

    print("\nFirst 5 Rows")
    print("-"*50)
    print(df.head())

    print("\nLast 5 Rows")
    print("-"*50)
    print(df.tail())

    input("\nPress Enter to continue...")


# =====================================
# KPI DASHBOARD
# =====================================

def kpi_dashboard():

    print("\n" + "="*50)
    print("📈 KPI DASHBOARD")
    print("="*50)

    total = len(df)
    spam = (df["label"] == "spam").sum()
    ham = (df["label"] == "ham").sum()

    print(f"📨 Total Messages     : {total}")
    print(f"🚫 Spam Messages      : {spam}")
    print(f"✅ Ham Messages       : {ham}")
    print(f"📊 Spam Percentage    : {(spam/total)*100:.2f}%")
    print(f"📩 Ham Percentage     : {(ham/total)*100:.2f}%")

    avg_words = df["message"].apply(lambda x: len(str(x).split())).mean()
    avg_chars = df["message"].apply(len).mean()

    print(f"📝 Avg Words/Message  : {avg_words:.2f}")
    print(f"🔤 Avg Characters     : {avg_chars:.2f}")

    longest = df["message"].str.len().max()

    print(f"📏 Longest Message    : {longest} characters")

    input("\nPress Enter to continue...")
# =====================================
# SPAM vs HAM ANALYSIS
# =====================================

def spam_analysis():

    print("\n" + "=" * 50)
    print("📧 SPAM VS HAM ANALYSIS")
    print("=" * 50)

    analysis = (
        df["label"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Messages")
    )

    print(analysis)

    input("\nPress Enter to continue...")


# =====================================
# TRAIN MACHINE LEARNING MODEL
# =====================================

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(df["message"])

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = MultinomialNB()

trained = False


def train_model():

    global trained

    print("\n" + "=" * 50)
    print("🤖 TRAINING MODEL")
    print("=" * 50)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"\n✅ Accuracy : {accuracy*100:.2f}%\n")

    print("Classification Report")
    print("-" * 50)
    print(classification_report(y_test, predictions))

    print("Confusion Matrix")
    print("-" * 50)
    print(confusion_matrix(y_test, predictions))

    trained = True

    input("\nPress Enter to continue...")


# =====================================
# PREDICT CUSTOM MESSAGE
# =====================================

def predict_message():

    if not trained:
        print("\n⚠ Please train the model first.")
        input("\nPress Enter...")
        return

    message = input("\nEnter SMS Message:\n\n")

    vector = vectorizer.transform([message])

    prediction = model.predict(vector)[0]

    probability = model.predict_proba(vector).max()

    print("\n" + "=" * 50)

    if prediction == "spam":
        print("🚫 Prediction : SPAM")
    else:
        print("✅ Prediction : HAM")

    print(f"Confidence : {probability*100:.2f}%")

    input("\nPress Enter to continue...")


# =====================================
# WORD FREQUENCY
# =====================================

def word_frequency():

    print("\n" + "=" * 50)
    print("🔤 WORD FREQUENCY")
    print("=" * 50)

    words = (
        " ".join(df["message"])
        .lower()
        .split()
    )

    freq = (
        pd.Series(words)
        .value_counts()
        .head(20)
    )

    print(freq)

    input("\nPress Enter to continue...")
# =====================================
# GENERATE CHARTS
# =====================================

def generate_charts():

    os.makedirs("charts", exist_ok=True)

    # Spam vs Ham
    plt.figure(figsize=(6,6))
    df["label"].value_counts().plot(
        kind="pie",
        autopct="%1.1f%%",
        startangle=90
    )
    plt.title("Spam vs Ham Messages")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig("charts/spam_vs_ham.png")
    plt.close()

    # Top Words
    words = " ".join(df["message"]).lower().split()

    top = pd.Series(words).value_counts().head(15)

    plt.figure(figsize=(10,5))
    top.plot(kind="bar")
    plt.title("Top 15 Most Common Words")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("charts/top_words.png")
    plt.close()

    print("\n✅ Charts saved inside charts/")

    input("\nPress Enter to continue...")


# =====================================
# EXPORT REPORT
# =====================================

def export_report():

    os.makedirs("reports", exist_ok=True)

    total = len(df)
    spam = (df["label"] == "spam").sum()
    ham = (df["label"] == "ham").sum()

    with open("reports/report.txt","w") as f:

        f.write("SPAMSHIELD REPORT\n")
        f.write("="*50+"\n\n")

        f.write(f"Total Messages : {total}\n")
        f.write(f"Spam Messages : {spam}\n")
        f.write(f"Ham Messages : {ham}\n")
        f.write(f"Spam Percentage : {(spam/total)*100:.2f}%\n")
        f.write(f"Ham Percentage : {(ham/total)*100:.2f}%\n\n")

        if trained:
            pred = model.predict(X_test)
            acc = accuracy_score(y_test,pred)

            f.write(f"Model Accuracy : {acc*100:.2f}%\n")

    print("\n✅ Report exported to reports/report.txt")

    input("\nPress Enter to continue...")


# =====================================
# MAIN MENU
# =====================================

while True:

    print("\n"+"="*45)
    print("🛡️ SPAMSHIELD")
    print("SMS Spam Detection System")
    print("="*45)

    print("1. Dataset Overview")
    print("2. KPI Dashboard")
    print("3. Spam vs Ham Analysis")
    print("4. Train Machine Learning Model")
    print("5. Predict Custom Message")
    print("6. Word Frequency Analysis")
    print("7. Generate Charts")
    print("8. Export Report")
    print("9. Exit")

    choice = input("\nChoose an option: ")

    if choice=="1":
        dataset_overview()

    elif choice=="2":
        kpi_dashboard()

    elif choice=="3":
        spam_analysis()

    elif choice=="4":
        train_model()

    elif choice=="5":
        predict_message()

    elif choice=="6":
        word_frequency()

    elif choice=="7":
        generate_charts()

    elif choice=="8":
        export_report()

    elif choice=="9":
        print("\n👋 Thank you for using SpamShield!")
        break

    else:
        print("\n❌ Invalid choice.")