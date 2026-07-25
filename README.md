# 🛡️ SpamShield

**SpamShield** is a Python-based Machine Learning application that detects whether an SMS message is **Spam** or **Ham (Not Spam)** using **Natural Language Processing (NLP)** techniques. The project combines data preprocessing, feature engineering, machine learning, visualization, and an interactive command-line interface to demonstrate an end-to-end text classification pipeline.

---

# 📖 Project Overview

Billions of SMS messages are exchanged every day, making spam detection an important cybersecurity and communication problem. SpamShield analyzes SMS messages by transforming raw text into numerical features using **TF-IDF Vectorization** and classifies them using the **Multinomial Naive Bayes** algorithm.

The application is designed to provide both predictive capabilities and exploratory analytics, allowing users to inspect the dataset, evaluate model performance, visualize insights, and test custom messages in real time.

---

# ✨ Key Features

* 📊 Dataset exploration and statistical overview
* 📈 Interactive KPI dashboard
* 📧 Spam vs Ham distribution analysis
* 🧹 Automatic dataset cleaning and preprocessing
* 🔤 TF-IDF text feature extraction
* 🤖 Machine Learning model training
* 🎯 SMS prediction with confidence score
* 📚 Word frequency analysis
* 📉 Automatic chart generation
* 📄 Exportable analysis report
* 🖥️ Interactive command-line dashboard

---

# 🧠 Machine Learning Pipeline

The classification workflow follows a complete NLP pipeline:

```
Raw SMS Messages
        │
        ▼
Data Cleaning
(Remove duplicates & missing values)
        │
        ▼
TF-IDF Vectorization
(Convert text into numerical vectors)
        │
        ▼
Train-Test Split
(80% Training • 20% Testing)
        │
        ▼
Multinomial Naive Bayes
        │
        ▼
Prediction & Evaluation
```

---

# 📂 Dataset

The project uses the **SMS Spam Collection Dataset**, which contains thousands of real-world SMS messages labeled as either **Spam** or **Ham**.

After preprocessing:

* Total Messages: **5,169**
* Spam Messages: **653**
* Ham Messages: **4,516**

Each record contains:

| Column      | Description                |
| ----------- | -------------------------- |
| **label**   | Spam or Ham classification |
| **message** | Original SMS message       |

---

# 🔬 Data Preprocessing

Before training the model, the dataset undergoes several preprocessing steps:

* Removal of unused columns
* Column renaming
* Duplicate record removal
* Missing value handling
* Dataset validation
* Memory usage calculation

These preprocessing steps ensure consistent, high-quality input for machine learning.

---

# ⚙️ Feature Engineering

SpamShield uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert text into numerical vectors.

TF-IDF assigns higher importance to informative words while reducing the influence of extremely common words such as:

* the
* is
* and
* to
* for

This representation enables the classifier to identify meaningful linguistic patterns associated with spam messages.

---

# 🤖 Machine Learning Model

The application uses the **Multinomial Naive Bayes** classifier, a probabilistic algorithm widely used for text classification.

### Why Multinomial Naive Bayes?

* Optimized for text data
* Extremely fast training
* Low computational cost
* High accuracy on sparse feature vectors
* Excellent performance with TF-IDF features

The dataset is divided into:

* **80% Training Data**
* **20% Testing Data**

Random State:

```
42
```

---

# 📊 Model Evaluation

The model is evaluated using multiple performance metrics.

### Metrics Used

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Example accuracy achieved:

```
96.52%
```

The confusion matrix provides a detailed breakdown of correctly and incorrectly classified spam and ham messages, allowing deeper analysis of model behavior.

---

# 📈 Analytics Dashboard

SpamShield includes several analytics modules that help users better understand the dataset.

### Dataset Overview

Displays:

* Dataset shape
* Memory usage
* Missing values
* Duplicate records
* Column names
* Sample records

### KPI Dashboard

Provides:

* Total messages
* Spam count
* Ham count
* Spam percentage
* Ham percentage
* Average words per message
* Average characters per message
* Longest SMS

### Spam Analysis

Displays the distribution of Spam and Ham messages, making class imbalance easy to identify.

### Word Frequency

Identifies the most frequently occurring words within the dataset, offering insights into common vocabulary patterns.

---

# 📊 Visualizations

The project automatically generates charts inside the **charts/** directory.

Generated visualizations include:

* Spam vs Ham Distribution
* Top Most Frequent Words

These charts provide a quick graphical summary of the dataset.

---

# 📄 Report Generation

SpamShield can export a complete analysis report containing:

* Dataset statistics
* Spam/Ham counts
* Percentage distribution
* Model accuracy (after training)

Reports are saved in the **reports/** directory for future reference.

---

# 💻 Interactive Command-Line Interface

The application includes a menu-driven interface with the following modules:

```
1. Dataset Overview
2. KPI Dashboard
3. Spam vs Ham Analysis
4. Train Machine Learning Model
5. Predict Custom Message
6. Word Frequency Analysis
7. Generate Charts
8. Export Report
9. Exit
```

---

# 🛠️ Technologies Used

### Programming Language

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-learn
* TF-IDF Vectorizer
* Multinomial Naive Bayes

### Visualization

* Matplotlib

---

# 📦 Project Structure

```
SpamShield/
│
├── data/
│   └── spam.csv
│
├── charts/
│
├── reports/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/SpamShield.git
cd SpamShield
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python main.py
```

---

# 🎯 Future Improvements

* Support multiple machine learning algorithms
* Integrate advanced text preprocessing (stemming and lemmatization)
* Add stop-word filtering and n-gram features
* Develop a Streamlit or Flask web interface
* Deploy the model as a REST API
* Support real-time email and phishing detection
* Compare multiple classifiers for performance benchmarking

---

# 👩‍💻 Author

**Codedivaa**

Computer Science Undergraduate | Machine Learning & AI Enthusiast

GitHub: https://github.com/codedivaa

If you'd like, I can also make it look like a **top-tier GitHub README** with badges, centered headers, icons, collapsible sections, and a more professional open-source layout.
