# Amazon Alexa Sentiment Analysis

## Overview

This is a portfolio-grade sentiment analysis application for Amazon Alexa product reviews built with Streamlit. The application uses a pre-trained Logistic Regression model with TF-IDF vectorization to classify customer reviews as positive or negative. It provides interactive visualizations, model performance metrics, real-time sentiment prediction capabilities, batch processing, and comprehensive data exploration tools.

**Status**: MVP Complete - All core features implemented and tested
**Last Updated**: November 5, 2025

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Framework**: Streamlit
- Single-page application with wide layout configuration
- Component-based UI using Streamlit's native widgets
- Real-time interactivity without page refreshes
- Caching mechanisms for performance optimization (`@st.cache_resource` for models, `@st.cache_data` for datasets)

**Visualization Strategy**:
- **Primary**: Plotly (Express and Graph Objects) for interactive charts
- **Secondary**: Seaborn and Matplotlib for static visualizations
- **Specialty**: WordCloud for text visualization
- Supports subplot compositions for multi-metric displays

**Rationale**: Streamlit chosen for rapid prototyping and ML model deployment without requiring separate frontend/backend architecture. Plotly preferred for interactivity, with fallback to traditional plotting libraries for specific use cases.

### Backend Architecture

**Machine Learning Pipeline**:
- **Model**: Logistic Regression (scikit-learn)
- **Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Persistence**: Joblib for model serialization
- **Prediction Flow**: Text → TF-IDF Transform → Model Prediction → Probability Scores

**Data Processing**:
- Pandas for data manipulation and analysis
- NumPy for numerical operations
- TSV file format for dataset storage

**Design Pattern**: Functional approach with cached resource loading to minimize redundant model/data loading operations. Models and vectorizers loaded once at startup and reused across sessions.

### Data Storage

**File-Based Storage**:
- Pre-trained models stored as `.joblib` files in `attached_assets/` directory
- Dataset stored as TSV (Tab-Separated Values) file
- No database dependency - all data loaded into memory at runtime

**Rationale**: File-based approach suitable for static ML models and read-only datasets. Eliminates database overhead for this use case where data doesn't change during runtime.

### Model Performance Evaluation

**Metrics Computed**:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Classification Report
- Probability distributions

**Purpose**: Transparency in model performance for end users and validation of prediction reliability.

## External Dependencies

### Python Libraries

**Core Framework**:
- `streamlit` - Web application framework

**Data Science Stack**:
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning (metrics calculation)

**Visualization**:
- `plotly` - Interactive plotting
- `seaborn` - Statistical visualization
- `matplotlib` - Base plotting library
- `wordcloud` - Text visualization

**ML Persistence**:
- `joblib` - Model serialization/deserialization

**Utilities**:
- `io` - Stream handling
- `base64` - Encoding support
- `datetime` - Timestamp management

### Pre-trained Assets

**Models** (in `attached_assets/`):
- `logistic_regression_model_1762366315001.joblib` - Trained classifier
- `tfidf_vectorizer (1)_1762366315002.joblib` - Text vectorizer
- `amazon_alexa_1762366314999.tsv` - Training/reference dataset

**Note**: Models are pre-trained and loaded at runtime. No active training pipeline exists in the current codebase - this is an inference-only application.

### Configuration

**Streamlit Page Config**:
- Title: "Amazon Alexa Sentiment Analysis"
- Icon: 🎯
- Layout: Wide mode
- Sidebar: Expanded by default