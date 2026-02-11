import pandas as pd
import joblib
import json
from sqlalchemy import create_engine
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

# Connect ke PostgreSQL
engine = create_engine("postgresql://postgres:Khanifan@localhost:5432/examcase03")

# Query fitur
query = """
SELECT
    s.stu_id,
    s.gender,
    DATE_PART('year', AGE(s.dob)) AS age,
    AVG(e.grade) AS avg_grade,
    COUNT(DISTINCT e.course_id) as course_count,
    COALESCE(SUM(EXTRACT(EPOCH FROM (gs.session_end - gs.session_start))/3600), 0) as total_study_hours,
    COUNT(DISTINCT sgf.feedback_id) as feedback_count
FROM student s
LEFT JOIN enrollment e ON s.stu_id = e.stu_id
LEFT JOIN group_session_log gsl ON s.stu_id = gsl.stu_id
LEFT JOIN group_session gs ON gs.session_id = gsl.session_id
LEFT JOIN student_group_feedback sgf ON sgf.stu_id = s.stu_id
GROUP BY s.stu_id, s.gender, s.dob;
"""

df = pd.read_sql(query, engine)

# Preprocessing
df['feedback_count'] = df['feedback_count'].fillna(0)
df['gender_encoded'] = df['gender'].map({'Male': 0, 'Female': 1})

# Label status target
def determine_status(grade):
    if grade >= 85:
        return 'Outstanding'
    elif grade >= 70:
        return 'Stable'
    else:
        return 'At Risk'

df['status'] = df['avg_grade'].apply(determine_status)

# Fitur & Label
features = ['avg_grade', 'total_study_hours', 'age', 'gender_encoded', 'feedback_count']
X = df[features]
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['status'])

# Train Models
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X, y)

rf_model = RandomForestClassifier()
rf_model.fit(X, y)

logreg_model = LogisticRegression(max_iter=200)
logreg_model.fit(X, y)

# Save models
joblib.dump(xgb_model, 'media/models/xgb_model.pkl')
joblib.dump(rf_model, 'media/models/rf_model.pkl')
joblib.dump(logreg_model, 'media/models/logreg_model.pkl')
joblib.dump(label_encoder, 'media/models/status_label_encoder.pkl')
with open('media/models/feature_columns.json', 'w') as f:
    json.dump(features, f)

print("✅ All models trained and saved successfully.")
