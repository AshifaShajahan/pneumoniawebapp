from django.db import models

# Create your models here.
from django.contrib.auth.hashers import make_password, check_password

class Doctor(models.Model):
    ROLE_CHOICES = [
        ('Pulmonologist', 'Pulmonologist'),
        ('Radiologist', 'Radiologist'),
        ('HealthCare_Professtional', 'HealthCare_Professtional'),
        ('General', 'General Physician'),
    ]

    full_name = models.CharField(max_length=150)
    email = models.EmailField(unique=True)
    hospital = models.ForeignKey('Hospital', on_delete=models.CASCADE, related_name='doctors')
    role = models.CharField(max_length=50, choices=ROLE_CHOICES)

    medical_number = models.CharField(max_length=5, unique=True)
    password = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

    def set_password(self, raw_password):
        self.password = make_password(raw_password)

    def check_password(self, raw_password):
        return check_password(raw_password, self.password)

    def __str__(self):
        return self.full_name




class Hospital(models.Model):
    hospital_name = models.CharField(max_length=200)
    email = models.EmailField(unique=True)
    password = models.CharField(max_length=100)
    phone = models.CharField(max_length=15)
    address = models.TextField()

    def __str__(self):
        return self.hospital_name
    
class HospitalImage(models.Model):
    hospital = models.ForeignKey(Hospital, on_delete=models.CASCADE, related_name="images")
    image = models.ImageField(upload_to="hospital_images/")
    
    prediction = models.CharField(max_length=50, null=True, blank=True)
    confidence = models.FloatField(null=True, blank=True)

    uploaded_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.hospital.hospital_name} - {self.prediction}"


    
class XRayScan(models.Model):
    doctor = models.ForeignKey(
        Doctor,
        on_delete=models.CASCADE,
        related_name="scans"
    )
    patient = models.CharField(max_length=100,null=True,blank=True)
    image = models.ImageField(upload_to='xray_images/')
    prediction = models.CharField(max_length=100, blank=True, null=True)
    confidence = models.FloatField(blank=True, null=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    heatmap = models.ImageField(upload_to='xray_images/')

    def __str__(self):
        return f"XRay Scan {self.id} - {self.prediction}"
