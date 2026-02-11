from django.urls import path
from . import views
from .views import reanalyze_sentiment

urlpatterns = [
    path('dashboard/', views.sentiment_dashboard, name='sentiment_dashboard'),
    path('dashboard/<str:course_name>/', views.sentiment_dashboard, name='sentiment_by_course'),
    path('api/feedback/', views.feedback_json, name='feedback_json'),
    path('reanalyze/', reanalyze_sentiment),
]
