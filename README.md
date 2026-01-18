# Automatic Question Type Detection for NLP Applications

An NLP machine learning project that automatically classifies questions into six question types using advanced text processing and machine learning models.

## Project Overview

This project builds a classification system to automatically detect and categorize different types of questions (WHO, WHAT, WHERE, WHEN, WHY, HOW) from text data. It uses multiple approaches including TF-IDF vectorization and state-of-the-art sentence transformers combined with machine learning models.

## Question Types

The classifier identifies the following question categories:
- **HUMAN** - Questions about people (e.g., "Who is the president?")
- **DESCRIPTION** - Questions asking for descriptions or explanations
- **ENTITY** - Questions about specific things or objects
- **LOCATION** - Questions about places (e.g., "Where is the capital?")
- **NUMERIC** - Questions asking for numbers or quantities (e.g., "How many?")

## Dataset

- **Source**: Question_Classification_Dataset.csv
- **Size**: 5,452 questions (5,381 after cleaning)
- **Features**: Questions, Category0, Category1, Category2
- **Distribution**: Slightly imbalanced with ENTITY (1,250), HUMAN, and DESCRIPTION being most common

## Project Structure

```
Automatic_Question_Type_Detection_for_NLP_Applications_2.ipynb
├── Libraries & Imports
├── Data Loading & Exploration
├── Exploratory Data Analysis (EDA)
│   ├── Missing values & duplicates check
│   ├── Class distribution analysis
│   ├── Text length analysis
│   ├── Word frequency per class
│   └── Word clouds visualization
├── Data Cleaning
│   ├── Remove useless columns
│   ├── Remove duplicate questions
│   └── Remove imbalanced classes (ABBREVIATION)
├── Text Preprocessing
│   ├── Lowercasing
│   ├── Remove numbers and punctuation
│   ├── Stopword removal (keeping question words)
│   └── Lemmatization
├── Feature Engineering
│   ├── TF-IDF Vectorization (8,000 features, 1-3 grams)
│   ├── Sentence Embeddings (Sentence-BERT)
│   ├── Numeric features (question length, WH-word counts)
│   └── Combined embeddings with numeric features
├── Model Training & Evaluation
│   ├── Logistic Regression (~85% accuracy)
│   └── LinearSVC (~87% accuracy)
└── Results & Visualization
    ├── Classification reports
    ├── Confusion matrices
    └── Performance metrics
```

## Key Features

### Text Preprocessing
- Converts text to lowercase
- Removes numbers and punctuation
- Removes stopwords while preserving question words
- Applies lemmatization for normalization

### Feature Engineering
1. **TF-IDF Vectorization**: Creates 8,000 feature vectors using unigrams, bigrams, and trigrams
2. **Sentence Embeddings**: Uses pre-trained Sentence-BERT (`all-MiniLM-L6-v2`) to capture semantic meaning
3. **Numeric Features**:
   - Question length (word count)
   - Individual WH-word counts (who, what, when, where, why, how, which)
   - Total WH-word count

### Models
1. **Logistic Regression**
   - Accuracy: ~85%
   - Well-balanced precision and recall
   - Handles class imbalance with class weights

2. **LinearSVC (Support Vector Classification)**
   - Accuracy: ~87%
   - Better at distinguishing between similar categories
   - Excellent performance on NUMERIC questions

## Results

### Model Performance
- **Best Model**: LinearSVC with ~87% accuracy
- **Strongest**: NUMERIC and HUMAN question detection
- **Challenging**: DESCRIPTION vs ENTITY distinction

### Key Insights
- Question length and WH-words are strong indicators of question type
- Sentence embeddings better capture semantic meaning than TF-IDF alone
- Combined approach (embeddings + numeric features) outperforms individual methods

## Installation

1. Clone or download the project files
2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Download required NLTK data (automatically handled in the notebook)

## Usage

To run the analysis:

1. Open the Jupyter notebook in VS Code or Jupyter Lab:
```bash
jupyter notebook Automatic_Question_Type_Detection_for_NLP_Applications_2.ipynb
```

2. Prepare your data:
   - Place `Question_Classification_Dataset.csv` in the project directory
   - Update the file path in the notebook if needed

3. Run cells sequentially from top to bottom

## Dependencies

See `requirements.txt` for complete list. Key packages:
- **Data Processing**: pandas, numpy
- **NLP**: nltk, sentence-transformers
- **ML**: scikit-learn
- **Visualization**: matplotlib, seaborn, wordcloud

## Notes

- The project was developed in Google Colab (uses `google.colab` for file uploads)
- ABBREVIATION class was removed due to insufficient samples (only 86 entries)
- 71 duplicate questions were identified and removed from the dataset

## Future Improvements

- Fine-tune Sentence-BERT model on the question dataset
- Implement ensemble methods combining multiple models
- Add cross-validation for more robust evaluation
- Handle class imbalance with SMOTE or data augmentation
- Test additional pre-trained models (BERT, RoBERTa)

## License

This project is for educational purposes.

## Author

Created for NLP Applications course/project
