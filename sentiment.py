import pandas as pd
import psycopg2
from sqlalchemy import create_engine
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import joblib

# ==== STEP 1: Connect to PostgreSQL ====
# ganti sesuai database lu
db_config = {
    "user": "postgres",
    "password": "bimasenay",
    "host": "localhost",
    "port": "5432",
    "database": "examcase03"
}

engine = create_engine(f"postgresql+psycopg2://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config['port']}/{db_config['database']}")
conn = engine.connect()

# ==== STEP 2: Ambil data feedback ====
query = """
SELECT f.feedback_id, f.feedback_text, f.stu_id, f.group_id, g.group_name, gc.course_name
FROM student_group_feedback f
JOIN "group" g ON f.group_id = g.group_id
LEFT JOIN (
    SELECT gm.group_id, c.course_name
    FROM group_member gm
    JOIN enrollment e ON gm.stu_id = e.stu_id
    JOIN course c ON e.course_id = c.course_id
    GROUP BY gm.group_id, c.course_name
    HAVING COUNT(*) = (
        SELECT MAX(count) FROM (
            SELECT COUNT(*) as count
            FROM group_member gm2
            JOIN enrollment e2 ON gm2.stu_id = e2.stu_id
            WHERE gm2.group_id = gm.group_id
            GROUP BY e2.course_id
        ) as sub
    )
) gc ON f.group_id = gc.group_id
WHERE f.feedback_text IS NOT NULL;
"""
df = pd.read_sql(query, conn)

# ==== STEP 3: Analisis Sentimen pakai VADER ====
analyzer = SentimentIntensityAnalyzer()

def classify_sentiment(text):
    score = analyzer.polarity_scores(text)['compound']
    if score >= 0.05:
        return 'positive'
    elif score <= -0.05:
        return 'negative'
    else:
        return 'neutral'

df['compound_score'] = df['feedback_text'].apply(lambda x: analyzer.polarity_scores(x)['compound'])
df['sentiment'] = df['feedback_text'].apply(classify_sentiment)

# ==== STEP 4: Simpan model ====
joblib.dump(analyzer, 'vader_model.pkl')

# ==== STEP 5: Simpan hasil ke table baru ====
df.to_sql('feedback_sentiment', engine, if_exists='replace', index=False)

print("✅ Sentiment analysis done and saved.")
