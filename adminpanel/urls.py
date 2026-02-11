from django.urls import path
from . import views

urlpatterns = [
    path('', views.admin_dashboard, name='admin_dashboard'),
    path('test/<int:model_id>/', views.test_model, name='test_model'),
    path('test_model2/', views.test_model2, name='test_model2'),
    path('test_model21', views.test_model21, name='test_model21'),
    path("test/vader/", views.test_model_vader, name="test_model_vader"),
    path('retrain/', views.retrain_model, name='retrain_model'),
]
