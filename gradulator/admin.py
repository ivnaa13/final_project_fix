from django.contrib import admin

# Register your models here.
# Since this app doesn't have its own models (uses external database),
# we'll keep this empty for now

# If you want to add model monitoring or logging in the future:
# from .models import PredictionLog
# 
# @admin.register(PredictionLog)
# class PredictionLogAdmin(admin.ModelAdmin):
#     list_display = ('timestamp', 'avg_grade', 'prediction', 'probability')
#     list_filter = ('prediction', 'timestamp')
#     readonly_fields = ('timestamp',)