# gradulator/models.py
from django.db import models  # ← baris ini wajib!

class PredictionResult(models.Model):
    avg_grade = models.FloatField()
    study_hours = models.FloatField()
    feedback_count = models.IntegerField()
    probability = models.FloatField()
    recommendations = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Prediction at {self.created_at}"
