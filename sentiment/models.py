from django.db import models

class FeedbackSentiment(models.Model):
    feedback_id = models.IntegerField()
    feedback_text = models.TextField()
    stu_id = models.IntegerField()
    group_id = models.IntegerField()
    group_name = models.CharField(max_length=100)
    course_name = models.CharField(max_length=100)
    compound_score = models.FloatField()
    sentiment = models.CharField(max_length=10)

    def __str__(self):
        return f"{self.group_name} - {self.sentiment}"
