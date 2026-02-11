from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static



urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('main.urls')),
    path('adminpanel/', include('adminpanel.urls')),
    path('user/', include('userpanel.urls')),
    path('sentiment/', include('sentiment.urls')),
    path('gradulator/', include('gradulator.urls')),  # Menambahkan path untuk aplikasi gradulator
]