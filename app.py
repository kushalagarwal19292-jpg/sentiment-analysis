import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from wordcloud import WordCloud
import io
import base64
from datetime import datetime

st.set_page_config(
    page_title="Amazon Alexa Sentiment Analysis",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_models():
    try:
        model = joblib.load('attached_assets/logistic_regression_model_1762366315001.joblib')
        vectorizer = joblib.load('attached_assets/tfidf_vectorizer (1)_1762366315002.joblib')
        return model, vectorizer
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None

@st.cache_data
def load_dataset():
    try:
        df = pd.read_csv('attached_assets/amazon_alexa_1762366314999.tsv', sep='\t', encoding='utf-8')
        df.columns = df.columns.str.strip()
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return None

def predict_sentiment(text, model, vectorizer):
    try:
        text_vectorized = vectorizer.transform([text])
        prediction = model.predict(text_vectorized)[0]
        probability = model.predict_proba(text_vectorized)[0]
        
        sentiment = "Positive" if prediction == 1 else "Negative"
        confidence = probability[prediction] * 100
        
        return sentiment, confidence, probability
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        return None, None, None

def create_gauge_chart(confidence, sentiment):
    color = "#28a745" if sentiment == "Positive" else "#dc3545"
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=confidence,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"{sentiment} Sentiment", 'font': {'size': 24}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#f8d7da'},
                {'range': [50, 75], 'color': '#fff3cd'},
                {'range': [75, 100], 'color': '#d4edda'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def create_confusion_matrix_plot(cm):
    fig = px.imshow(cm, 
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Negative', 'Positive'],
                    y=['Negative', 'Positive'],
                    color_continuous_scale='Blues',
                    text_auto=True)
    fig.update_layout(title="Confusion Matrix", height=400)
    return fig

def create_wordcloud(text_data, sentiment_type):
    text = ' '.join(text_data.astype(str))
    wordcloud = WordCloud(width=800, height=400, 
                          background_color='white',
                          colormap='Greens' if sentiment_type == 'Positive' else 'Reds',
                          max_words=100).generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'{sentiment_type} Reviews Word Cloud', fontsize=16, pad=20)
    return fig

def main():
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 1rem;
        }
        .sub-header {
            font-size: 1.2rem;
            color: #666;
            text-align: center;
            margin-bottom: 2rem;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 24px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 50px;
            padding-left: 20px;
            padding-right: 20px;
        }
        </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<p class="main-header">🎯 Amazon Alexa Sentiment Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Portfolio-Grade ML Application | Logistic Regression + TF-IDF</p>', unsafe_allow_html=True)
    
    model, vectorizer = load_models()
    df = load_dataset()
    
    if model is None or vectorizer is None or df is None:
        st.error("Failed to load models or dataset. Please check the files.")
        return
    
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["🏠 Home", "🔮 Real-Time Prediction", "📁 Batch Analysis", "📈 Model Performance", "🔍 Data Exploration", "📊 Visualizations"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📋 About")
    st.sidebar.info(
        """
        This application uses a **Logistic Regression** model 
        with **TF-IDF vectorization** to analyze sentiment 
        in Amazon Alexa reviews.
        
        **Dataset:** Amazon Alexa Reviews  
        **Total Reviews:** 3,150  
        **Model Type:** Supervised Learning  
        **Features:** TF-IDF Word Embeddings
        """
    )
    
    if page == "🏠 Home":
        show_home(df, model, vectorizer)
    elif page == "🔮 Real-Time Prediction":
        show_prediction_page(model, vectorizer)
    elif page == "📁 Batch Analysis":
        show_batch_analysis(model, vectorizer, df)
    elif page == "📈 Model Performance":
        show_model_performance(model, vectorizer, df)
    elif page == "🔍 Data Exploration":
        show_data_exploration(df)
    elif page == "📊 Visualizations":
        show_visualizations(df, model, vectorizer)

def show_home(df, model, vectorizer):
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📝 Total Reviews", f"{len(df):,}")
    with col2:
        positive_pct = (df['feedback'].sum() / len(df)) * 100
        st.metric("😊 Positive Reviews", f"{positive_pct:.1f}%")
    with col3:
        avg_rating = df['rating'].mean()
        st.metric("⭐ Average Rating", f"{avg_rating:.2f}")
    with col4:
        st.metric("🎯 Model Type", "Logistic Regression")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Dataset Overview")
        st.dataframe(df.head(10), use_container_width=True, height=400)
    
    with col2:
        st.subheader("🎯 Quick Sentiment Test")
        sample_reviews = df['verified_reviews'].dropna().sample(5).tolist()
        selected_review = st.selectbox("Select a sample review:", sample_reviews)
        
        if st.button("🔍 Analyze Sentiment", type="primary"):
            sentiment, confidence, probs = predict_sentiment(selected_review, model, vectorizer)
            
            if sentiment:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Sentiment", sentiment)
                with col_b:
                    st.metric("Confidence", f"{confidence:.2f}%")
                
                st.progress(confidence / 100)
    
    st.markdown("---")
    st.subheader("📈 Sentiment Distribution")
    
    sentiment_counts = df['feedback'].value_counts()
    fig = px.pie(
        values=sentiment_counts.values,
        names=['Negative', 'Positive'],
        title='Overall Sentiment Distribution',
        color_discrete_sequence=['#ff6b6b', '#51cf66']
    )
    st.plotly_chart(fig, use_container_width=True)

def show_prediction_page(model, vectorizer):
    st.header("🔮 Real-Time Sentiment Prediction")
    
    st.markdown("""
    Enter any review text below to get instant sentiment analysis with confidence scores.
    The model will classify the sentiment as **Positive** or **Negative** and provide
    probability distributions.
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_input = st.text_area(
            "Enter your review:",
            height=150,
            placeholder="Type or paste a product review here...",
            help="Enter a review to analyze its sentiment"
        )
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            predict_button = st.button("🎯 Predict Sentiment", type="primary", use_container_width=True)
        with col_btn2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
    
    with col2:
        st.markdown("### 💡 Try These Examples")
        examples = [
            "Love my Echo! Best purchase ever!",
            "Terrible product. Doesn't work as advertised.",
            "It's okay, nothing special but does the job.",
            "Amazing sound quality and easy setup. Highly recommend!",
            "Waste of money. Very disappointed."
        ]
        
        for i, example in enumerate(examples):
            if st.button(f"📝 Example {i+1}", key=f"example_{i}", use_container_width=True):
                user_input = example
                predict_button = True
    
    if clear_button:
        user_input = ""
        st.rerun()
    
    if predict_button and user_input:
        with st.spinner("Analyzing sentiment..."):
            sentiment, confidence, probabilities = predict_sentiment(user_input, model, vectorizer)
            
            if sentiment:
                st.success("✅ Analysis Complete!")
                
                col1, col2, col3 = st.columns([1, 1, 1])
                
                with col1:
                    st.markdown("### 🎯 Prediction")
                    sentiment_color = "green" if sentiment == "Positive" else "red"
                    st.markdown(f"<h1 style='text-align: center; color: {sentiment_color};'>{sentiment}</h1>", 
                               unsafe_allow_html=True)
                
                with col2:
                    st.markdown("### 📊 Confidence Score")
                    st.markdown(f"<h1 style='text-align: center; color: #1f77b4;'>{confidence:.2f}%</h1>", 
                               unsafe_allow_html=True)
                
                with col3:
                    st.markdown("### 🎲 Probability")
                    st.markdown(f"<p style='text-align: center;'>Negative: {probabilities[0]*100:.2f}%</p>", 
                               unsafe_allow_html=True)
                    st.markdown(f"<p style='text-align: center;'>Positive: {probabilities[1]*100:.2f}%</p>", 
                               unsafe_allow_html=True)
                
                st.markdown("---")
                
                gauge_fig = create_gauge_chart(confidence, sentiment)
                st.plotly_chart(gauge_fig, use_container_width=True)
                
                prob_fig = go.Figure(data=[
                    go.Bar(name='Probability', 
                          x=['Negative', 'Positive'], 
                          y=probabilities * 100,
                          marker_color=['#ff6b6b', '#51cf66'])
                ])
                prob_fig.update_layout(
                    title='Sentiment Probability Distribution',
                    yaxis_title='Probability (%)',
                    height=300
                )
                st.plotly_chart(prob_fig, use_container_width=True)

def show_batch_analysis(model, vectorizer, df):
    st.header("📁 Batch Analysis")
    
    st.markdown("""
    Upload a CSV or TSV file containing reviews for batch sentiment analysis.
    Your file should have a column named `verified_reviews` or `review` containing the text to analyze.
    """)
    
    tab1, tab2 = st.tabs(["📤 Upload File", "📋 Use Sample Data"])
    
    with tab1:
        uploaded_file = st.file_uploader(
            "Choose a CSV or TSV file",
            type=['csv', 'tsv', 'txt'],
            help="Upload a file with reviews to analyze"
        )
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.tsv') or uploaded_file.name.endswith('.txt'):
                    batch_df = pd.read_csv(uploaded_file, sep='\t')
                else:
                    batch_df = pd.read_csv(uploaded_file)
                
                st.success(f"✅ File uploaded successfully! Found {len(batch_df)} rows.")
                
                review_column = st.selectbox(
                    "Select the column containing reviews:",
                    batch_df.columns.tolist()
                )
                
                if st.button("🚀 Start Batch Analysis", type="primary"):
                    process_batch_analysis(batch_df, review_column, model, vectorizer)
                    
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
    
    with tab2:
        st.info("Using the Amazon Alexa dataset for batch analysis")
        
        sample_size = st.slider("Select number of reviews to analyze:", 10, 500, 100)
        
        if st.button("🚀 Analyze Sample Data", type="primary"):
            sample_df = df.sample(n=sample_size, random_state=42)
            process_batch_analysis(sample_df, 'verified_reviews', model, vectorizer)

def process_batch_analysis(batch_df, review_column, model, vectorizer):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    predictions = []
    confidences = []
    
    for idx, review in enumerate(batch_df[review_column]):
        if pd.notna(review):
            sentiment, confidence, _ = predict_sentiment(str(review), model, vectorizer)
            predictions.append(sentiment)
            confidences.append(confidence)
        else:
            predictions.append("Unknown")
            confidences.append(0)
        
        progress_bar.progress((idx + 1) / len(batch_df))
        status_text.text(f"Processing: {idx + 1}/{len(batch_df)}")
    
    batch_df['Predicted_Sentiment'] = predictions
    batch_df['Confidence'] = confidences
    
    status_text.success("✅ Analysis Complete!")
    progress_bar.empty()
    
    st.subheader("📊 Results Summary")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        positive_count = sum(1 for p in predictions if p == "Positive")
        st.metric("😊 Positive", positive_count)
    with col2:
        negative_count = sum(1 for p in predictions if p == "Negative")
        st.metric("😔 Negative", negative_count)
    with col3:
        avg_confidence = np.mean(confidences)
        st.metric("📊 Avg Confidence", f"{avg_confidence:.2f}%")
    
    st.dataframe(batch_df, use_container_width=True, height=400)
    
    csv = batch_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name=f"sentiment_analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        type="primary"
    )

def show_model_performance(model, vectorizer, df):
    st.header("📈 Model Performance Metrics")
    
    st.markdown("""
    Comprehensive evaluation of the sentiment analysis model on the Amazon Alexa dataset.
    """)
    
    with st.spinner("Calculating performance metrics..."):
        df_clean = df.dropna(subset=['verified_reviews', 'feedback'])
        
        X_text = df_clean['verified_reviews'].astype(str)
        y_true = df_clean['feedback'].values
        
        X_vectorized = vectorizer.transform(X_text)
        y_pred = model.predict(X_vectorized)
        y_prob = model.predict_proba(X_vectorized)
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 Accuracy", f"{accuracy*100:.2f}%")
    with col2:
        st.metric("🎓 Precision", f"{precision*100:.2f}%")
    with col3:
        st.metric("🔍 Recall", f"{recall*100:.2f}%")
    with col4:
        st.metric("⚖️ F1-Score", f"{f1*100:.2f}%")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔲 Confusion Matrix")
        cm_fig = create_confusion_matrix_plot(cm)
        st.plotly_chart(cm_fig, use_container_width=True)
        
        st.markdown(f"""
        **Matrix Interpretation:**
        - True Negatives: {cm[0][0]}
        - False Positives: {cm[0][1]}
        - False Negatives: {cm[1][0]}
        - True Positives: {cm[1][1]}
        """)
    
    with col2:
        st.subheader("📊 Performance Metrics Chart")
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Score': [accuracy*100, precision*100, recall*100, f1*100]
        })
        
        fig = px.bar(metrics_df, x='Metric', y='Score', 
                     title='Model Performance Metrics',
                     color='Score',
                     color_continuous_scale='Viridis')
        fig.update_layout(yaxis_range=[0, 100], height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.subheader("📋 Detailed Classification Report")
    report = classification_report(y_true, y_pred, 
                                   target_names=['Negative', 'Positive'],
                                   output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)

def show_data_exploration(df):
    st.header("🔍 Data Exploration")
    
    tab1, tab2, tab3 = st.tabs(["📊 Dataset Statistics", "🔎 Sample Reviews", "📈 Rating Analysis"])
    
    with tab1:
        st.subheader("Dataset Overview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📋 Basic Information")
            st.write(f"**Total Reviews:** {len(df):,}")
            st.write(f"**Columns:** {len(df.columns)}")
            st.write(f"**Date Range:** {df['date'].min()} to {df['date'].max()}")
            
            st.markdown("### 🎨 Product Variations")
            variations = df['variation'].value_counts().head(10)
            st.dataframe(variations, use_container_width=True)
        
        with col2:
            st.markdown("### ⭐ Rating Distribution")
            rating_counts = df['rating'].value_counts().sort_index()
            fig = px.bar(x=rating_counts.index, y=rating_counts.values,
                        labels={'x': 'Rating', 'y': 'Count'},
                        title='Distribution of Ratings')
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("Sample Reviews by Sentiment")
        
        sentiment_filter = st.radio("Filter by sentiment:", ["All", "Positive", "Negative"])
        
        if sentiment_filter == "Positive":
            filtered_df = df[df['feedback'] == 1]
        elif sentiment_filter == "Negative":
            filtered_df = df[df['feedback'] == 0]
        else:
            filtered_df = df
        
        sample_df = filtered_df.sample(min(20, len(filtered_df)))
        
        for idx, row in sample_df.iterrows():
            sentiment_label = "😊 Positive" if row['feedback'] == 1 else "😔 Negative"
            with st.expander(f"{sentiment_label} | Rating: {'⭐' * row['rating']} | {row['date']}"):
                st.write(f"**Product:** {row['variation']}")
                st.write(f"**Review:** {row['verified_reviews']}")
    
    with tab3:
        st.subheader("Rating vs Sentiment Analysis")
        
        rating_sentiment = df.groupby('rating')['feedback'].agg(['mean', 'count']).reset_index()
        rating_sentiment.columns = ['Rating', 'Positive_Rate', 'Count']
        rating_sentiment['Positive_Rate'] = rating_sentiment['Positive_Rate'] * 100
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig.add_trace(
            go.Bar(name="Review Count", x=rating_sentiment['Rating'], 
                  y=rating_sentiment['Count'], marker_color='lightblue'),
            secondary_y=False,
        )
        
        fig.add_trace(
            go.Scatter(name="Positive Rate (%)", x=rating_sentiment['Rating'], 
                      y=rating_sentiment['Positive_Rate'], 
                      marker_color='red', mode='lines+markers'),
            secondary_y=True,
        )
        
        fig.update_layout(title='Rating Distribution vs Positive Sentiment Rate', height=400)
        fig.update_xaxes(title_text="Rating")
        fig.update_yaxes(title_text="Review Count", secondary_y=False)
        fig.update_yaxes(title_text="Positive Rate (%)", secondary_y=True)
        
        st.plotly_chart(fig, use_container_width=True)

def show_visualizations(df, model, vectorizer):
    st.header("📊 Advanced Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["☁️ Word Clouds", "📈 Trends", "🎨 Interactive Charts"])
    
    with tab1:
        st.subheader("Word Cloud Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 😊 Positive Reviews")
            positive_reviews = df[df['feedback'] == 1]['verified_reviews'].dropna()
            if len(positive_reviews) > 0:
                fig_pos = create_wordcloud(positive_reviews, 'Positive')
                st.pyplot(fig_pos)
        
        with col2:
            st.markdown("### 😔 Negative Reviews")
            negative_reviews = df[df['feedback'] == 0]['verified_reviews'].dropna()
            if len(negative_reviews) > 0:
                fig_neg = create_wordcloud(negative_reviews, 'Negative')
                st.pyplot(fig_neg)
    
    with tab2:
        st.subheader("Sentiment Trends Over Time")
        
        df_copy = df.copy()
        df_copy['date'] = pd.to_datetime(df_copy['date'], format='%d-%b-%y', errors='coerce')
        df_copy = df_copy.dropna(subset=['date'])
        df_copy['year_month'] = df_copy['date'].dt.to_period('M')
        
        trend_data = df_copy.groupby('year_month')['feedback'].agg(['mean', 'count']).reset_index()
        trend_data['year_month'] = trend_data['year_month'].astype(str)
        trend_data['positive_rate'] = trend_data['mean'] * 100
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=trend_data['year_month'],
            y=trend_data['positive_rate'],
            mode='lines+markers',
            name='Positive Rate (%)',
            line=dict(color='green', width=3)
        ))
        
        fig.update_layout(
            title='Positive Sentiment Rate Over Time',
            xaxis_title='Month',
            yaxis_title='Positive Rate (%)',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.subheader("Interactive Sentiment Analysis")
        
        variation_sentiment = df.groupby('variation').agg({
            'feedback': ['mean', 'count'],
            'rating': 'mean'
        }).reset_index()
        
        variation_sentiment.columns = ['Variation', 'Positive_Rate', 'Count', 'Avg_Rating']
        variation_sentiment['Positive_Rate'] = variation_sentiment['Positive_Rate'] * 100
        variation_sentiment = variation_sentiment.sort_values('Count', ascending=False).head(10)
        
        fig = px.scatter(variation_sentiment, 
                        x='Avg_Rating', 
                        y='Positive_Rate',
                        size='Count',
                        hover_data=['Variation'],
                        title='Product Variation: Rating vs Sentiment',
                        labels={'Avg_Rating': 'Average Rating', 
                               'Positive_Rate': 'Positive Sentiment Rate (%)'},
                        color='Positive_Rate',
                        color_continuous_scale='RdYlGn')
        
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Top 10 Product Variations by Review Count")
        fig2 = px.bar(variation_sentiment, 
                     x='Variation', 
                     y='Count',
                     color='Positive_Rate',
                     title='Review Count by Product Variation',
                     color_continuous_scale='Viridis')
        fig2.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)

if __name__ == "__main__":
    main()
