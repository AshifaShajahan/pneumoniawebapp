from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('about/', views.about, name='about'),
    path('doctor/', views.doctor, name='doctor'),
    path('blog/', views.blog, name='blog'),
    path('single-blog/', views.single_blog, name='single_blog'),
    path('contact/', views.contact, name='contact'),
    path('services/', views.services, name='services'),
    path('department/', views.department, name='department'),
    path('elements/', views.elements, name='elements'),
    path('register/', views.register_view, name='register'),
    path('login/', views.login_view, name='login'),
    path('userhome/', views.userhome, name='userhome'),
    path('logout/', views.logout_view, name='logout'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('profile/', views.profile, name='profile'),
    path('predict/', views.predict_pneumonia, name='predict'),
    path('history/', views.prediction_history, name='history'),
    path('edit-profile/',views.edit_profile, name='edit_profile'),

    

    path('admin-login/', views.admin_login, name='admin_login'),
    path('admin-dashboard/', views.admin_dashboard, name='admin_dashboard'),
    path('admin-logout/', views.admin_logout, name='admin_logout'),

    path('admin-doctors/', views.admin_doctors, name='admin_doctors'),
    path('delete-doctor/<int:doctor_id>/', views.delete_doctor, name='delete_doctor'),

    path('admin-history/', views.admin_history, name='admin_history'),

    path('hospital/register/', views.hospital_register, name='hospital_register'),
    path('hospital/login/', views.hospital_login, name='hospital_login'),
    path('hospital_dashboard/', views.hospital_dashboard, name='hospital_dashboard'),
    path('hospital/logout/', views.hospital_logout, name='hospital_logout'),
    path("hospital_profile/", views.hospital_profile, name="hospital_profile"),
    path("hospital_edit_profile/", views.hospital_edit_profile, name="hospital_edit_profile"),
    # path("upload_hospital_image/", views.upload_hospital_image, name="upload_hospital_image"),
    path("hospital/view-images/", views.view_hospital_images, name="view_hospital_images"),
    path('delete_scan/<int:scan_id>/', views.delete_scan, name='delete_scan'),
    path("admin_hospital_history/",views.admin_hospital_history,name='admin_hospital_history'),

    path('hospital_doctors/', views.hospital_doctors, name='hospital_doctors'),
]
