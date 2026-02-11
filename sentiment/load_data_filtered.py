import os, sys, django
import pandas as pd
from sqlalchemy import create_engine

# Setup Django
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'dsweb.settings')
django.setup()

from sentiment.models import FeedbackSentiment

# Connect to PostgreSQL
engine = create_engine("postgresql+psycopg2://postgres:bimasenay@localhost:5432/examcase03")
df = pd.read_sql("SELECT * FROM feedback_sentiment", engine)

# --- STEP 1: Remove clones ---
# keep only one feedback_id per group_id (assumption: one true course)
df_clean = df.drop_duplicates(subset=["feedback_id", "group_id"], keep="first")

# --- STEP 2: Clear previous data ---
FeedbackSentiment.objects.all().delete()

# --- STEP 3: Import cleaned feedback into Django DB ---
for _, row in df_clean.iterrows():
    FeedbackSentiment.objects.create(
        feedback_id=row["feedback_id"],
        feedback_text=row["feedback_text"],
        stu_id=row["stu_id"],
        group_id=row["group_id"],
        group_name=row["group_name"],
        course_name=row["course_name"],
        compound_score=row["compound_score"],
        sentiment=row["sentiment"].lower().strip()
    )

print("✅ Cleaned feedback imported (1 feedback_id per group only)")
