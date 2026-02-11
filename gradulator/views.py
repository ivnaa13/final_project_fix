# gradulator/views.py
from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import os
import joblib
import pandas as pd
import json
import numpy as np
from sqlalchemy import create_engine

from .models import PredictionResult

# Database Configuration
DATABASE_CONFIG = {
    'host': 'localhost',
    'port': '5433',
    'dbname': 'examcase03',  # Changed to examcase03
    'user': 'postgres',
    'password': '132005'
}

def get_db_engine():
    """Create and return database engine"""
    config = DATABASE_CONFIG
    return create_engine(
        f"postgresql://{config['user']}:{config['password']}@{config['host']}:{config['port']}/{config['dbname']}"
    )

def gradulator_view(request):
    """Main gradulator view with real data from database"""
    try:
        # Get data from database
        engine = get_db_engine()
        
        # Query to get student insights from examcase03 database
        query = """
        SELECT 
            s.stu_id,
            s.gender,
            DATE_PART('year', AGE(s.dob)) AS age,
            COALESCE(AVG(e.grade), 0) as avg_grade,
            COALESCE(SUM(EXTRACT(EPOCH FROM (gs.session_end - gs.session_start))/3600), 0) as total_study_hours,
            COUNT(DISTINCT sgf.feedback_id) as feedback_count,
            NOW() as created_at
        FROM student s
        LEFT JOIN enrollment e ON s.stu_id = e.stu_id
        LEFT JOIN group_session_log gsl ON s.stu_id = gsl.stu_id
        LEFT JOIN group_session gs ON gs.session_id = gsl.session_id
        LEFT JOIN student_group_feedback sgf ON sgf.stu_id = s.stu_id
        GROUP BY s.stu_id, s.gender, s.dob
        ORDER BY s.stu_id
        LIMIT 10
        """
        
        df = pd.read_sql(query, engine)
        
        # Convert to list of dictionaries for template
        insights = []
        for _, row in df.iterrows():
            # Calculate probability based on simple heuristics (since we don't have trained model)
            avg_grade = row['avg_grade']
            study_hours = row['total_study_hours']
            feedback_count = row['feedback_count']
            
            # Simple probability calculation
            grade_score = min(avg_grade / 100 * 40, 40)  # Max 40 points
            hours_score = min(study_hours / 200 * 30, 30)  # Max 30 points  
            feedback_score = min(feedback_count / 10 * 30, 30)  # Max 30 points
            
            probability = max(min(grade_score + hours_score + feedback_score, 100), 0)
            
            # Generate recommendations
            recommendations = []
            if avg_grade < 70:
                recommendations.append("Improve grades")
            if study_hours < 100:
                recommendations.append("Increase study hours")
            if feedback_count < 5:
                recommendations.append("More feedback engagement")
            
            insights.append({
                'stu_id': row['stu_id'],
                'avg_grade': round(avg_grade, 1),
                'study_hours': round(study_hours, 1),
                'feedback_count': int(feedback_count),
                'probability': round(probability, 1),
                'recommendations': '; '.join(recommendations) if recommendations else 'Keep up good work',
                'created_at': row['created_at'].strftime('%Y-%m-%d %H:%M:%S')
            })
        
        # Also get recent predictions from PredictionResult model
        recent_predictions = PredictionResult.objects.order_by('-created_at')[:5]
        for pred in recent_predictions:
            insights.append({
                'stu_id': 'PRED',
                'avg_grade': pred.avg_grade,
                'study_hours': pred.study_hours,
                'feedback_count': pred.feedback_count,
                'probability': pred.probability,
                'recommendations': pred.recommendations,
                'created_at': pred.created_at.strftime('%Y-%m-%d %H:%M:%S')
            })
        
    except Exception as e:
        print(f"Database error: {e}")
        # Fallback to model data if database fails
        insights = PredictionResult.objects.order_by('-created_at')[:10]
        insights = [
            {
                'stu_id': 'PRED',
                'avg_grade': pred.avg_grade,
                'study_hours': pred.study_hours,
                'feedback_count': pred.feedback_count, 
                'probability': pred.probability,
                'recommendations': pred.recommendations,
                'created_at': pred.created_at.strftime('%Y-%m-%d %H:%M:%S')
            }
            for pred in insights
        ]
    
    return render(request, 'gradulator.html', {'insights': insights})

@csrf_exempt
def predict_from_form(request):
    """Predict graduation probability from form input"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            avg_grade = float(data.get('avg_grade', 0))
            study_hours = float(data.get('study_hours', 0))
            feedback_count = int(data.get('feedback_count', 0))

            # Try to load ML model first
            try:
                model_path = os.path.join(settings.MEDIA_ROOT, 'models', 'rf_on_time_graduation.pkl')
                features_path = os.path.join(settings.MEDIA_ROOT, 'models', 'feature_columns_on_time.json')

                if os.path.exists(model_path) and os.path.exists(features_path):
                    model = joblib.load(model_path)
                    with open(features_path) as f:
                        feature_columns = json.load(f)

                    # Create input data matching exact feature order from training
                    input_data = {
                        'age': 21,  # Default age
                        'gender': 1,  # Default gender (encoded)
                        'avg_grade': avg_grade,
                        'total_study_hours': study_hours,
                        'feedback_count': feedback_count
                    }
                    
                    # Ensure exact order matches training
                    ordered_data = []
                    for col in feature_columns:
                        if col in input_data:
                            ordered_data.append(input_data[col])
                        else:
                            ordered_data.append(0)  # Default value
                    
                    # Create DataFrame with proper column names
                    input_df = pd.DataFrame([ordered_data], columns=feature_columns)
                    
                    # Make prediction
                    probability = model.predict_proba(input_df)[0][1] * 100
                    
                else:
                    raise FileNotFoundError("Model files not found")
                    
            except Exception as model_error:
                print(f"Model loading error: {model_error}")
                # Fallback to heuristic calculation
                grade_score = min(avg_grade / 4.0 * 40, 40)  # Assuming GPA out of 4.0
                hours_score = min(study_hours / 200 * 30, 30)
                feedback_score = min(feedback_count / 10 * 30, 30)
                probability = max(min(grade_score + hours_score + feedback_score, 100), 0)

            # Generate recommendations based on input values
            recommendations = []
            if avg_grade < 3.0:
                recommendations.append("Focus on improving your GPA - aim for 3.0+")
            if avg_grade < 2.5:
                recommendations.append("Seek academic support and tutoring immediately")
                
            if study_hours < 100:
                recommendations.append("Increase study hours to at least 100h per semester")
            if study_hours < 50:
                recommendations.append("Significantly increase your study commitment")
                
            if feedback_count < 5:
                recommendations.append("Engage more with assignments and feedback")
            if feedback_count < 3:
                recommendations.append("Participate actively in all course activities")
            
            # Add positive recommendations for good performance
            if avg_grade >= 3.5 and study_hours >= 120 and feedback_count >= 8:
                recommendations.append("Excellent performance! Keep up the great work")
            elif probability >= 80:
                recommendations.append("You're on track for success - maintain consistency")
            elif probability >= 60:
                recommendations.append("Good progress - focus on areas needing improvement")
            else:
                recommendations.append("Consider meeting with academic advisor for support plan")

            # Ensure we have at least some recommendations
            if not recommendations:
                recommendations.append("Continue working hard and stay consistent")

            # Save prediction to database
            PredictionResult.objects.create(
                avg_grade=avg_grade,
                study_hours=study_hours,
                feedback_count=feedback_count,
                probability=round(probability, 1),
                recommendations="; ".join(recommendations)
            )

            return JsonResponse({
                'success': True,
                'probability': round(probability, 1),
                'recommendations': recommendations,
                'factors': {
                    'grade_impact': round(min(avg_grade / 4.0 * 100, 100), 1),
                    'study_impact': round(min(study_hours / 200 * 100, 100), 1),
                    'feedback_impact': round(min(feedback_count / 10 * 100, 100), 1)
                }
            })

        except Exception as e:
            print(f"Prediction error: {e}")
            return JsonResponse({
                'success': False, 
                'error': f'Prediction failed: {str(e)}'
            })

    return JsonResponse({'success': False, 'error': 'Invalid request method'})

@require_http_methods(["GET"])
def get_student_data(request):
    """API endpoint to get student data from examcase03 database"""
    try:
        engine = get_db_engine()
        
        query = """
        SELECT 
            s.stu_id,
            s.first_name || ' ' || s.last_name as full_name,
            s.gender,
            DATE_PART('year', AGE(s.dob)) AS age,
            COALESCE(AVG(e.grade), 0) as avg_grade,
            COUNT(DISTINCT e.course_id) as course_count,
            COALESCE(SUM(EXTRACT(EPOCH FROM (gs.session_end - gs.session_start))/3600), 0) as total_study_hours,
            COUNT(DISTINCT sgf.feedback_id) as feedback_count
        FROM student s
        LEFT JOIN enrollment e ON s.stu_id = e.stu_id
        LEFT JOIN group_session_log gsl ON s.stu_id = gsl.stu_id
        LEFT JOIN group_session gs ON gs.session_id = gsl.session_id
        LEFT JOIN student_group_feedback sgf ON sgf.stu_id = s.stu_id
        GROUP BY s.stu_id, s.first_name, s.last_name, s.gender, s.dob
        ORDER BY s.stu_id
        LIMIT 50
        """
        
        df = pd.read_sql(query, engine)
        students_data = df.to_dict('records')
        
        return JsonResponse({
            'success': True,
            'data': students_data,
            'count': len(students_data)
        })
        
    except Exception as e:
        print(f"Database query error: {e}")
        return JsonResponse({
            'success': False,
            'error': str(e)
        })