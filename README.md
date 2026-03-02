# Medical-Text-Mining-NLP📝

**Status:** Completed  
**Goal:** Build a Natural Language Processing (NLP) pipeline to clean unstructured medical transcriptions and classify them into their correct medical specialty using Machine Learning.

## 📌 Overview
Up to 80% of healthcare data is unstructured text (doctor's notes, discharge summaries). This project demonstrates the ability to extract mathematical patterns from raw human language. By converting clinical text into vectorized features, this model automatically categorizes medical notes, a process that can save hospitals thousands of hours in manual triage and billing categorization.

## 📊 The Data
* **Source:** Medical Transcriptions Dataset (Kaggle)
* **Scope:** Filtered to the top 4 most common clinical specialties (Surgery, Consult - History and Phy., Cardiovascular/Pulmonary, Orthopedic) to ensure adequate training volumes.
* **Features:** Raw clinical text (`transcription`).

## 🛠️ Tech Stack
* **Language:** Python 3.13
* **Libraries:** `nltk` (Text Preprocessing), `scikit-learn` (TF-IDF Vectorization, Naive Bayes), `wordcloud`, `pandas`, `seaborn`
* **Environment:** VS Code, Jupyter Notebooks

## 🧠 Methodology
1. **Text Preprocessing:** Engineered a custom cleaning function using `re` and `nltk` to convert text to lowercase, strip punctuation/numbers, and remove both standard English stop words and domain-specific medical stop words (e.g., "patient", "procedure").
2. **Vectorization:** Transformed the cleaned text into numerical format using `TfidfVectorizer`, capping the vocabulary at the 3000 most significant terms.
3. **Modeling:** Trained a `MultinomialNB` (Naive Bayes) classifier, which is highly optimized for text/document classification based on word probabilities.
4. **Evaluation:** Evaluated multi-class performance using a Confusion Matrix and Classification Report, analyzing Precision and Recall trade-offs across overlapping medical specialties.

## 📈 Key Results
* **Overall Accuracy:** 68%
* **Highest Performing Class:** `Consult - History and Phy.` achieved a 96% Recall, highlighting the model's ability to easily identify highly structured diagnostic language.
* **Clinical Overlap:** The model struggled slightly distinguishing `Orthopedic` notes from general `Surgery` notes, which accurately reflects the high vocabulary overlap (e.g., "incision", "suture", "anesthesia") in the real world.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt` (Note: Script will download necessary `nltk` tokenizers automatically).
3. Open `notebooks/01_medical_nlp_classification.ipynb` and execute the cells to view the WordCloud and classification metrics.