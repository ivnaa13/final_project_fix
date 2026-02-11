from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
import pandas as pd
from sqlalchemy import create_engine, text
from django.views.decorators.csrf import csrf_exempt
import joblib
import pandas as pd
import numpy as np
import json
from sqlalchemy import create_engine, text


@csrf_exempt
def user_dashboard(request):
    chart_data = [0, 0, 0]
    bar_data = []
    student_rows = []
    total_students = 0
    count_outstanding = 0
    count_stable = 0
    count_at_risk = 0
    prediction = None
    selected_model = 'xgb_model'

    engine = create_engine("postgresql://postgres:132005@localhost:5433/examcase03")

    # Load all models
    models = {
        'xgb_model': joblib.load("media/models/xgb_model.pkl"),
        'rf_model': joblib.load("media/models/rf_model.pkl"),
        'logreg_model': joblib.load("media/models/logreg_model.pkl")
    }
    label_encoder = joblib.load("media/models/status_label_encoder.pkl")
    with open("media/models/feature_columns.json") as f:
        feature_columns = json.load(f)


    # HANDLE FORM PREDIKSI
    if request.method == 'POST':
        try:
            name = request.POST.get('name')
            gender = request.POST.get('gender')
            age = int(request.POST.get('age'))
            avg_grade = float(request.POST.get('avg_grade'))
            study_hours = float(request.POST.get('study_hours'))
            feedback = int(request.POST.get('feedback'))

            # prediksi status
            if avg_grade >= 85:
                prediction = 'Outstanding'
            elif avg_grade >= 70:
                prediction = 'Stable'
            else:
                prediction = 'At Risk'

            insert_query = """
                INSERT INTO student_prediction (name, gender, age, avg_grade, study_hours, feedback_count, predicted_status)
                VALUES (:name, :gender, :age, :avg_grade, :study_hours, :feedback, :status)
            """

            with engine.begin() as conn:  # begin auto-commits
                conn.execute(text(insert_query), {
                    'name': name,
                    'gender': gender,
                    'age': age,
                    'avg_grade': avg_grade,
                    'study_hours': study_hours,
                    'feedback': feedback,
                    'status': prediction
                })
                print(f"✅ Inserted: {name} with status {prediction}")

        except Exception as e:
            print("❌ Insert error:", e)

    # LOAD DASHBOARD DATA (GABUNG STUDENT & PREDIKSI)
    try:
        query = """
        SELECT
            s.name,
            s.gender,
            DATE_PART('year', AGE(s.dob)) AS age,
            AVG(e.grade) AS avg_grade,
            COALESCE(SUM(EXTRACT(EPOCH FROM (gs.session_end - gs.session_start))/3600), 0) AS study_hours,
            COUNT(DISTINCT sgf.feedback_id) AS feedback_count,
            NULL AS predicted_status
        FROM student s
        LEFT JOIN enrollment e ON s.stu_id = e.stu_id
        LEFT JOIN group_session_log gsl ON s.stu_id = gsl.stu_id
        LEFT JOIN group_session gs ON gs.session_id = gsl.session_id
        LEFT JOIN student_group_feedback sgf ON sgf.stu_id = s.stu_id
        GROUP BY s.stu_id

        UNION ALL

        SELECT
            name,
            gender,
            age,
            avg_grade,
            study_hours,
            feedback_count,
            predicted_status
        FROM student_prediction
        """

        df = pd.read_sql(query, engine)
        df['feedback_count'] = df['feedback_count'].fillna(0)
        df['gender'] = df['gender'].map({'Male': 'Male', 'Female': 'Female'})

        # fallback logika status
        if 'predicted_status' in df.columns:
            df['status'] = df['predicted_status'].combine_first(
                df['avg_grade'].apply(lambda g: 'Outstanding' if g >= 85 else 'Stable' if g >= 70 else 'At Risk')
            )
        else:
            df['status'] = df['avg_grade'].apply(lambda g: 'Outstanding' if g >= 85 else 'Stable' if g >= 70 else 'At Risk')

        total_students = len(df)
        count_outstanding = (df['status'] == 'Outstanding').sum()
        count_stable = (df['status'] == 'Stable').sum()
        count_at_risk = (df['status'] == 'At Risk').sum()
        chart_data = [int(count_outstanding), int(count_stable), int(count_at_risk)]

        grouped = df.groupby('gender')['avg_grade'].mean().reset_index()
        bar_data = grouped.to_dict(orient='records')

        student_rows = df.sort_values(by='name')[
            ['name', 'avg_grade', 'study_hours', 'feedback_count', 'age', 'gender', 'status']
        ].to_dict('records')

    except Exception as e:
        print("Dashboard query error:", e)

    return render(request, 'userpanel/dashboard.html', {
        'chart_data': chart_data,
        'bar_data': bar_data,
        'student_rows': student_rows,
        'total_students': total_students,
        'count_outstanding': count_outstanding,
        'count_stable': count_stable,
        'count_at_risk': count_at_risk,
        'prediction': prediction
    })
