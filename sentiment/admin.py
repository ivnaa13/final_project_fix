from django.contrib import admin
from .models import FeedbackSentiment

@admin.register(FeedbackSentiment)
class FeedbackSentimentAdmin(admin.ModelAdmin):
    list_display = ("feedback_id", "group_name", "course_name", "sentiment", "compound_score")
    search_fields = ("group_name", "course_name", "sentiment")
    list_filter = ("sentiment", "course_name")
