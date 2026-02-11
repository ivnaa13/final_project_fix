from django.db import models

# Create your models here.
class MLModel(models.Model):
    name = models.CharField(max_length=100)
    creator = models.CharField(max_length=100)
    use_case = models.CharField(max_length=100)
    model_type = models.CharField(max_length=50)  # classification, regression, etc
    date_created = models.DateTimeField(auto_now_add=True)
    dataset_name = models.CharField(max_length=100)
    model_file = models.FileField(upload_to='models/')

    def __str__(self):
        return self.name