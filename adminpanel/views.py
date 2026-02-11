from django.shortcuts import render, get_object_or_404, redirect
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import FileSystemStorage
from .models import MLModel
from sqlalchemy import create_engine, text
from django.contrib.auth.decorators import login_required


import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb


# -----------------------
# View: Dashboard
# -----------------------
@login_required
def admin_dashboard(request):
    models = MLModel.objects.all()
    return render(request, 'adminpanel/admin_list.html', {'models': models})

# -----------------------
# View: Bimasena
# -----------------------
from django.shortcuts import render, get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import FileSystemStorage
from .models import MLModel
from sqlalchemy import create_engine, text

import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb

# -----------------------
# View: Dashboard
# -----------------------
def admin_dashboard(request):
    models = MLModel.objects.all()
    return render(request, 'adminpanel/admin_list.html', {'models': models})

# -----------------------
# View: Test Model with Input Validation
# -----------------------
@csrf_exempt
def test_model(request, model_id):
    model_obj = get_object_or_404(MLModel, pk=model_id)
    result = None
    feature_columns = []
    recommendation = None
    explanation = None
    model_description = "This model predicts student performance categories (Outstanding, Stable, At Risk) based on numeric academic and behavioral features."

    try:
        model_path = os.path.join("media", model_obj.model_file.name)
        if os.path.exists(model_path):
            model = joblib.load(model_path)
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")

        label_encoder = joblib.load("media/models/status_label_encoder.pkl")
        with open("media/models/feature_columns.json") as f:
            feature_columns = json.load(f)

    except Exception as e:
        result = f"Error loading model: {e}"

    if request.method == 'POST':
        try:
            input_data = []
            for col in feature_columns:
                val = float(request.POST.get(col["name"]))
                input_data.append(val)

            avg_grade, total_study_hours, age, gender_encoded, feedback_count = input_data

            if not (0 <= avg_grade <= 100):
                raise ValueError("Average grade must be between 0 and 100.")
            if not (0 <= total_study_hours <= 300):
                raise ValueError("Total study hours must be reasonable (0–300 hours).")
            if not (10 <= age <= 50):
                raise ValueError("Age must be realistic (10–50 years).")
            if feedback_count < 0:
                raise ValueError("Feedback count cannot be negative.")

            input_array = np.array([input_data])
            pred = model.predict(input_array)[0]
            result = label_encoder.inverse_transform([pred])[0]

            if result == "At Risk":
                if avg_grade < 70:
                    explanation = "Low average grade is the main reason for the risk status."
                elif total_study_hours < 20:
                    explanation = "Insufficient study time contributes to the 'At Risk' status."
            elif result == "Outstanding":
                if avg_grade >= 85 and total_study_hours > 100:
                    explanation = "High grade and intense study activity support the 'Outstanding' status."
            elif result == "Stable":
                explanation = "The student shows stable academic performance."

        except ValueError as ve:
            result = f"⚠️ Invalid input: {ve}"
        except Exception as e:
            result = f"Error predicting: {e}"

    rekom = {
        'Outstanding': "High performer, potential mentor.",
        'Stable': "Regular monitoring is recommended to boost potential.",
        'At Risk': "Immediate academic counseling is advised."
    }
    recommendation = rekom.get(result) if result in rekom else None

    return render(request, 'adminpanel/test_model.html', {
        'model': model_obj,
        'result': result,
        'features': feature_columns,
        'recommendation': recommendation,
        'explanation': explanation,
        'model_description': model_description  # <-- Tambahan
    })




# -----------------------
# View: Khanifan
# -----------------------
def test_model2(request):
    model_info = {
        'name': 'Support Vector Machine',
        'use_case': 'This model segments students based on their learning behavior to help personalize educational strategies.',
        'clusters': {
            0: "Silent Doer",
            1: "Super Engaged",
            2: "Thoughtful Responder"
        },
        'recommendations': {
            0: "Encourage to be more vocal and collaborate in teams.",
            1: "Maintain enthusiasm! Could serve as role models or mentors.",
            2: "Assign reflective tasks and group discussions."
        },
        'input_labels': {
            'avg_duration': "Average Study Duration (minutes)",
            'login_frequency': "Login Frequency",
            'avg_feedback_length': "Average Feedback Length (characters)",
            'assignments_completed': "Number of Assignments Completed",
            'participation_rate': "Participation Rate (%)",
            'gender': "Gender",
        }
    }

    model_path = os.path.join('media', 'models', 'svm_cluster_model.pkl')
    scaler_path = os.path.join('media', 'models', 'cluster_scaler.pkl')
    feature_path = os.path.join('media', 'models', 'cluster_features.json')

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        with open(feature_path) as f:
            feature_columns = json.load(f)
    except Exception as e:
        return render(request, 'adminpanel/test_model2.html', {
            'result': f"Error loading model: {e}",
            'features': [],
            'model_info': model_info
        })

    result = cluster_id = cluster_name = recommendation = explanation = None

    if request.method == 'POST':
        try:
            input_data = []
            for col in feature_columns:
                val = request.POST.get(col)
                if val is None:
                    raise ValueError(f"Missing input: {col}")
                input_data.append(float(val))

            input_array = np.array([input_data])
            input_scaled = scaler.transform(input_array)
            cluster_id = model.predict(input_scaled)[0]

            cluster_name = model_info['clusters'].get(cluster_id, f"Cluster {cluster_id}")
            recommendation = model_info['recommendations'].get(cluster_id, "")

            # More descriptive explanation based on cluster
            if cluster_id == 0:
                explanation = ("This student tends to work quietly and independently, "
                               "showing consistent but reserved engagement in learning activities.")
            elif cluster_id == 1:
                explanation = ("This student is highly engaged and active, often participating "
                               "enthusiastically and potentially taking leadership roles.")
            elif cluster_id == 2:
                explanation = ("This student reflects thoughtfully on their learning, preferring "
                               "to analyze and respond carefully rather than react impulsively.")
            else:
                explanation = f"The student's behavior fits into cluster '{cluster_name}'."

            result = f"Cluster ID: {cluster_id}"

        except Exception as e:
            result = f"Error predicting: {e}"

    return render(request, 'adminpanel/test_model2.html', {
        'result': result,
        'features': feature_columns,
        'model_info': model_info,
        'cluster_id': cluster_id,
        'cluster_name': cluster_name,
        'recommendation': recommendation,
        'explanation': explanation,
    })


def test_model21(request):
    model_info = {
        'name': 'Agglomerative Classifier v1',
        'use_case': 'This model segments students by their behavior patterns to guide tailored interventions.',
        'clusters': {
            0: "Engaged Archivers",
            1: "Reflective Contributors",
            2: "Passive Observers",
            3: "Minimal Participants"
        },
        'recommendations': {
            0: "Keep up the good performance! Consider giving extra challenges or mentoring roles.",
            1: "Encourage open discussions and promote independent exploration.",
            2: "Light intervention needed. Might benefit from additional motivation.",
            3: "Needs special attention. Try to identify reasons for low participation."
        },
        'input_labels': {
            'avg_duration': "Average Study Duration (minutes)",
            'login_frequency': "Login Frequency",
            'avg_feedback_length': "Average Feedback Length (characters)",
            'assignments_completed': "Number of Assignments Completed",
            'participation_rate': "Participation Rate (%)",
            'gender': "Gender",
        }
    }

    model_path = os.path.join('media', 'models', 'agglo_svm_cluster_model.pkl')
    scaler_path = os.path.join('media', 'models', 'agglo_cluster_scaler.pkl')
    feature_path = os.path.join('media', 'models', 'agglo_cluster_features.json')

    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        with open(feature_path) as f:
            feature_columns = json.load(f)
    except Exception as e:
        return render(request, 'adminpanel/test_model2.html', {
            'result': f"Error loading model: {e}",
            'features': [],
            'model_info': model_info
        })

    result = cluster_id = cluster_name = recommendation = explanation = None

    if request.method == 'POST':
        try:
            input_data = []
            for col in feature_columns:
                val = request.POST.get(col)
                if val is None:
                    raise ValueError(f"Missing input: {col}")
                input_data.append(float(val))

            input_array = np.array([input_data])
            input_scaled = scaler.transform(input_array)
            cluster_id = model.predict(input_scaled)[0]

            cluster_name = model_info['clusters'].get(cluster_id, f"Cluster {cluster_id}")
            recommendation = model_info['recommendations'].get(cluster_id, "")

            # Descriptive explanation per cluster
            if cluster_id == 0:
                explanation = ("This student is highly engaged and consistently active, "
                               "often organizing and archiving their learning materials.")
            elif cluster_id == 1:
                explanation = ("This student thoughtfully contributes and reflects, "
                               "actively participating in discussions and deepening understanding.")
            elif cluster_id == 2:
                explanation = ("This student tends to observe passively, showing minimal active engagement.")
            elif cluster_id == 3:
                explanation = ("This student participates minimally and may require additional support to engage.")
            else:
                explanation = f"The student's behavior fits into cluster '{cluster_name}'."

            result = f"Cluster ID: {cluster_id}"

        except Exception as e:
            result = f"Error predicting: {e}"

    return render(request, 'adminpanel/test_model2.html', {
        'result': result,
        'features': feature_columns,
        'model_info': model_info,
        'cluster_id': cluster_id,
        'cluster_name': cluster_name,
        'recommendation': recommendation,
        'explanation': explanation,
    })

# -----------------------
# View: Retrain
# -----------------------
@csrf_exempt
def retrain_model(request):
    result = None
    accuracy = None
    report = None
    model = None
    model_options = ['XGBoost', 'RandomForest', 'LogisticRegression']
    engine = create_engine("postgresql://postgres:Khanifan@localhost:5432/examcase03")

    if request.method == 'POST':
        model_type = request.POST.get('model_type')
        use_csv = request.POST.get('use_csv')
        label_encoder = LabelEncoder()

        try:
            # ambil data
            if use_csv == 'on':
                uploaded_file = request.FILES.get('dataset')
                fs = FileSystemStorage()
                filename = fs.save(uploaded_file.name, uploaded_file)
                file_path = fs.path(filename)
                df = pd.read_csv(file_path)
            else:
                query = """
                SELECT s.stu_id, s.gender, DATE_PART('year', AGE(s.dob)) AS age,
                       AVG(e.grade) AS avg_grade,
                       COALESCE(SUM(EXTRACT(EPOCH FROM (gs.session_end - gs.session_start))/3600), 0) AS total_study_hours,
                       COUNT(DISTINCT sgf.feedback_id) AS feedback_count
                FROM student s
                LEFT JOIN enrollment e ON s.stu_id = e.stu_id
                LEFT JOIN group_session_log gsl ON s.stu_id = gsl.stu_id
                LEFT JOIN group_session gs ON gs.session_id = gsl.session_id
                LEFT JOIN student_group_feedback sgf ON sgf.stu_id = s.stu_id
                GROUP BY s.stu_id, s.gender, s.dob
                """
                df = pd.read_sql(text(query), engine)

            # preprocessing
            df['feedback_count'] = df['feedback_count'].fillna(0)
            df['gender_encoded'] = LabelEncoder().fit_transform(df['gender'])
            df['status'] = df['avg_grade'].apply(lambda g: 'Outstanding' if g >= 85 else 'Stable' if g >= 70 else 'At Risk')

            X = df[['avg_grade', 'total_study_hours', 'age', 'gender_encoded', 'feedback_count']]
            y = label_encoder.fit_transform(df['status'])

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            # pilih model
            if model_type == 'XGBoost':
                model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
                filename = 'xgb_model.pkl'
            elif model_type == 'RandomForest':
                model = RandomForestClassifier()
                filename = 'rf_model.pkl'
            else:
                model = LogisticRegression(max_iter=1000)
                filename = 'logreg_model.pkl'

            # training & evaluasi
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True)

            # rename 'f1-score' agar bisa dipakai di template
            for label in report:
                if isinstance(report[label], dict) and 'f1-score' in report[label]:
                    report[label]['f1_score'] = report[label].pop('f1-score')

            # simpan model
            joblib.dump(model, f'media/models/{filename}')
            joblib.dump(label_encoder, 'media/models/status_label_encoder.pkl')
            with open('media/models/feature_columns.json', 'w') as f:
                json.dump(list(X.columns), f)

            result = f"{model_type} retraining completed and saved as {filename}"

        except Exception as e:
            result = f"❌ Retrain Error: {e}"

    return render(request, 'adminpanel/retrain_model.html', {
        'result': result,
        'model_options': model_options,
        'retrain_accuracy': accuracy,
        'retrain_report': report
    })
    
    
from django.views.decorators.csrf import csrf_exempt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer 
import joblib, json

@csrf_exempt
def test_model_vader(request):
    result, explanation, recommendation = None, None, None
    model_description = "This VADER-based model performs sentiment analysis on English text input to classify it as Positive, Negative, or Neutral."

    if request.method == "POST":
        try:
            text_input = request.POST.get("text_input")
            if not text_input or text_input.strip() == "":
                raise ValueError("Text input is empty.")

            analyzer = SentimentIntensityAnalyzer()
            scores = analyzer.polarity_scores(text_input)
            compound = scores['compound']

            if compound >= 0.05:
                result = "Positive"
            elif compound <= -0.05:
                result = "Negative"
            else:
                result = "Neutral"

            explanation = f"Compound score: {compound:.2f}"
            if result == "Positive":
                recommendation = "Great! Keep the positivity flowing."
            elif result == "Negative":
                recommendation = "Consider revising or addressing concerns."
            else:
                recommendation = "The sentiment is neutral. More context might help."

        except Exception as e:
            result = f"Error predicting: {e}"

    return render(request, "adminpanel/test_model_vader.html", {
        "result": result,
        "explanation": explanation,
        "recommendation": recommendation,
        "model_description": model_description  # <-- Tambahan
    })
