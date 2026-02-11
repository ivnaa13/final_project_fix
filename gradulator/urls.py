# gradulator/urls.py
from django.urls import path
from .views import gradulator_view, predict_from_form

urlpatterns = [
    path('', gradulator_view, name='gradulator-home'),
    path('predict_form/', predict_from_form, name='predict-form'),
]
