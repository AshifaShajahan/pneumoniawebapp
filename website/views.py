from django.shortcuts import render, redirect
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.shortcuts import render

from django.http import HttpResponseRedirect
import os
import random
import torch
import numpy as np
import cv2
from django.conf import settings
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])
import torch
import torch.nn as nn
from torchvision import models
import os
from django.conf import settings

device = torch.device("cpu")

# 1️⃣ Recreate the same architecture
model = models.regnet_y_3_2gf(weights=None)

num_ftrs = model.fc.in_features
model.fc = nn.Sequential(
    nn.Linear(num_ftrs, 512),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(512, 3)
)
activations = []
gradients = []
# 2️⃣ Load weights
MODEL_PATH = os.path.join(settings.BASE_DIR, 'model.pth')
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))

# 3️⃣ Set evaluation mode
model.eval()

# 4️⃣ Class names
class_names = ['BACTERIAL','NORMAL','VIRAL']
target_layer = model.trunk_output[-1]
for param in model.parameters():
    param.requires_grad = True

def forward_hook(module, input, output):
    activations.clear()
    activations.append(output)

def backward_hook(module, grad_input, grad_output):
    gradients.clear()
    gradients.append(grad_output[0])

handle_f = target_layer.register_forward_hook(forward_hook)
handle_b = target_layer.register_full_backward_hook(backward_hook)



import tensorflow as tf
import cv2
from tensorflow.keras.models import Model
from django.shortcuts import redirect
from .models import XRayScan, Doctor

def generate_gradcam(model, img_array, pred_index=None):

    import tensorflow as tf

    # Get nested models correctly
    base_model = model.layers[0]          # sequential_1
    mobilenet = base_model.layers[0]      # Functional MobileNet
    gap_layer = base_model.layers[1]      # GlobalAveragePooling2D
    classifier = model.layers[1]          # Final Dense head

    # Last convolution layer
    last_conv_layer = mobilenet.get_layer("out_relu")

    # Build gradient model ONLY up to MobileNet
    grad_model = tf.keras.models.Model(
        inputs=mobilenet.input,
        outputs=[last_conv_layer.output, mobilenet.output]
    )

    img_array = tf.convert_to_tensor(img_array, dtype=tf.float32)

    with tf.GradientTape() as tape:

        conv_outputs, mobilenet_output = grad_model(img_array, training=False)

        # Manually pass through remaining layers
        x = gap_layer(mobilenet_output)
        predictions = classifier(x)

        if pred_index is None:
            pred_index = tf.argmax(predictions[0])

        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)

    # Safety check
    if grads is None:
        raise ValueError("Gradients are None. Model graph not connected.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()


from django.shortcuts import render
from django.conf import settings
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np
import os

from .models import XRayScan

np.set_printoptions(suppress=True)
import io
import base64

def predict_pneumonia(request):

    # prediction_result = None
    # confidence_score = None
    # normal_prob = 0
    # pneumonia_prob = 0
    # uploaded_image = None
    # heatmap_image = None
    # result = None
    prediction_result = None
    confidence_score = None
    normal_prob = 0
    pneumonia_prob = 0
    viral_prob = 0
    uploaded_image = None
    heatmap_image = None
    result = None

    if request.method == "POST" and request.FILES.get("image"):

        doctor_id = request.session.get("doctor_id")
        if not doctor_id:
            doctor_id = 1

        doctor = Doctor.objects.get(id=doctor_id)
        patient_name = request.POST.get("patient")
        image_file = request.FILES["image"]

        img = Image.open(image_file).convert("RGB")

        image = transform(img)
        input_tensor = image.unsqueeze(0).to(device)

        model.zero_grad()

        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()

        output[:, pred_class].backward()

        print("Raw output:", output)

        handle_f.remove()
        handle_b.remove()

        grad = gradients[0].detach().cpu().numpy()[0]
        act = activations[0].detach().cpu().numpy()[0]

        weights = np.mean(grad, axis=(1, 2))

        cam = np.zeros(act.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            cam += w * act[i]

        cam = np.maximum(cam, 0)

        if cam.max() != 0:
            cam = cam / cam.max()

        cam = cv2.resize(cam, (224, 224))

        # ORIGINAL IMAGE
        img_display = np.array(img.resize((224, 224)))

        file_name = image_file.name


            
        # prediction label
        if pred_class == 2:
            result = "Viral"
        elif pred_class == 1:
            result = "Normal"
        elif pred_class == 0:
            result = "Bacterial"

        xray = XRayScan.objects.create(
            doctor=doctor,
            patient=patient_name,
            image=image_file
        )

        MODEL_PATH = os.path.join(settings.BASE_DIR, 'final.h5')
        LABELS_PATH = os.path.join(settings.BASE_DIR, 'labels.txt')

        model1 = load_model(MODEL_PATH, compile=False)

        image = Image.open(image_file).convert("RGB")
        size = (224, 224)

        image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

        image_array = np.asarray(image)

        normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

        data = np.expand_dims(normalized_image_array, axis=0)

        prediction = model1.predict(data)

        print('prediction is', prediction)

        index = np.argmax(prediction)

        print('index is', index)

        if index == 0:
            result = "Normal"
        elif index == 1:
            result = "Bacterial"
        elif index == 2:
            result = "Viral"



        # ✅ uploaded image to base64
        buffer2 = io.BytesIO()
        img.save(buffer2, format="PNG")
        uploaded_image = base64.b64encode(buffer2.getvalue()).decode()

        # Only generate GradCAM if prediction is NOT Normal
        heatmap_image = None
        if result != "Normal":

            # 🔥 HEATMAP GENERATION
            heatmap = np.uint8(255 * cam)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

            superimposed = cv2.addWeighted(img_display, 0.6, heatmap, 0.4, 0)

            # ✅ heatmap to base64
            heatmap_pil = Image.fromarray(superimposed)
            buffer = io.BytesIO()
            heatmap_pil.save(buffer, format="PNG")
            heatmap_image = base64.b64encode(buffer.getvalue()).decode()
        else:
            heatmap_image = uploaded_image


        # xray.prediction = result
        # xray.confidence = pred_class
        # xray.heatmap = heatmap_image
        # xray.save()


        # import torch.nn.functional as F

        # output = model(input_tensor)
        # probs = F.softmax(output, dim=1).detach().cpu().numpy()[0]

        # # Assign probabilities for template
        # normal_prob = float(probs[1] * 100)   # NORMAL class index 1
        # pneumonia_prob = float(probs[0] * 100) # BACTERIAL class index 0
        # confidence_score = float(probs[2] * 100) # VIRAL class index 2

        # Get highest probability from TensorFlow prediction
        confidence_score = float(np.max(prediction) * 100)

        # Reset values
        normal_prob = 0
        pneumonia_prob = 0
        viral_prob = 0

        if index == 0:  # Normal
            normal_prob = confidence_score

        elif index == 1:  # Bacterial
            pneumonia_prob = confidence_score

        elif index == 2:  # Viral
            viral_prob = confidence_score

        xray.prediction = result
        xray.confidence = confidence_score
        xray.heatmap = heatmap_image
        xray.save()

    return render(request, "predict.html", {
        "prediction": result,
        "confidence": confidence_score,
        "viral_prob": viral_prob,
        "normal_prob": normal_prob,
        "pneumonia_prob": pneumonia_prob,
        "uploaded_image": uploaded_image,
        "heatmap_image": heatmap_image,
    })

def prediction_history(request):

    # scans = XRayScan.objects.all().order_by('-uploaded_at')
    scans = XRayScan.objects.filter(
        doctor_id=request.session.get("doctor_id")
    ).order_by('-uploaded_at')

    return render(request, "history.html", {
        'scans': scans
    })








def home(request):
    return render(request, 'home.html')

# def userhome(request):
#     return render(request, 'userhome.html')

def about(request):
    return render(request, 'about.html')

def doctor(request):
    return render(request, 'doctor.html')

def blog(request):
    return render(request, 'blog.html')

def single_blog(request):
    return render(request, 'single_blog.html')

def contact(request):
    return render(request, 'contact.html')

def services(request):
    return render(request, 'services.html')

def department(request):
    return render(request, 'department.html')

def elements(request):
    return render(request, 'elements.html')




def dashboard(request):
    return render(request, 'dashboard.html')



# from django.shortcuts import render, redirect
# from django.http import HttpResponseRedirect
# from .models import Doctor
# from django.utils import timezone
# from django.contrib import messages


# def register_view(request):
#     if request.method == "POST":
#         full_name = request.POST.get("full_name", "").strip()
#         email = request.POST.get("email", "").strip()
#         hospital_name = request.POST.get("hospital_name", "").strip()
#         role = request.POST.get("role")
#         medical_number = request.POST.get("medical_number", "").strip()
#         password1 = request.POST.get("password1")
#         password2 = request.POST.get("password2")

#         # Empty field validation
#         if not all([full_name, email, hospital_name, role, medical_number, password1, password2]):
#             messages.error(request, "All fields are required.")
#             return redirect("register")

#         # Email unique
#         if Doctor.objects.filter(email=email).exists():
#             messages.error(request, "Email already registered.")
#             return redirect("register")

#         # Medical number unique
#         if Doctor.objects.filter(medical_number=medical_number).exists():
#             messages.error(request, "Medical ID already exists.")
#             return redirect("register")

#         # Password match
#         if password1 != password2:
#             messages.error(request, "Passwords do not match.")
#             return redirect("register")

#         # Password length
#         if len(password1) < 8:
#             messages.error(request, "Password must be at least 8 characters.")
#             return redirect("register")

#         # Create doctor
#         doctor = Doctor(
#             full_name=full_name,
#             email=email,
#             hospital_name=hospital_name,
#             role=role,
#             medical_number=medical_number
#         )
#         doctor.set_password(password1)
#         doctor.save()

#         messages.success(request, "Doctor registered successfully.")
#         return redirect("login")

#     return render(request, "register.html")

# def login_view(request):
#     if request.method == "POST":
#         medical_number = request.POST.get("medical_number")
#         password = request.POST.get("password")

#         try:
#             doctor = Doctor.objects.get(medical_number=medical_number)

#             if doctor.check_password(password):
#                 request.session["doctor_id"] = doctor.id
#                 request.session["doctor_name"] = doctor.full_name
#                 return redirect("userhome")
#             else:
#                 messages.error(request, "Invalid password.")

#         except Doctor.DoesNotExist:
#             messages.error(request, "Doctor not found.")

#     return render(request, "login.html")

# from django.shortcuts import render, redirect
# from .models import Doctor, XRayScan



# def userhome(request):
#     doctor_id = request.session.get("doctor_id")

#     if not doctor_id:
#         return redirect("login")

#     try:
#         doctor = Doctor.objects.get(id=doctor_id)
#     except Doctor.DoesNotExist:
#         return redirect("login")

#     total_scans = XRayScan.objects.filter(doctor=doctor).count()
#     pneumonia_cases = XRayScan.objects.filter(doctor=doctor, prediction="Pneumonia").count()
#     normal_cases = XRayScan.objects.filter(doctor=doctor, prediction="Normal").count()

#     # 👇 Recent Patient History
#     recent_scans = XRayScan.objects.filter(doctor=doctor).order_by('-uploaded_at')[:5]

#     context = {
#         "doctor": doctor,
#         "total_scans": total_scans,
#         "pneumonia_cases": pneumonia_cases,
#         "normal_cases": normal_cases,
#         "recent_scans": recent_scans
#     }

#     return render(request, "userhome.html", context)

# def logout_view(request):
#     logout(request)
#     messages.success(request, 'You have been logged out successfully.')
#     return redirect('home')

# def profile(request):
#     doctor_id = request.session.get("doctor_id")

#     if not doctor_id:
#         return redirect("login")

#     doctor = Doctor.objects.get(id=doctor_id)

#     pneumonia_count = doctor.scans.filter(
#         prediction__icontains="PNEUMONIA"
#     ).count()

#     normal_count = doctor.scans.filter(
#         prediction__icontains="NORMAL"
#     ).count()

#     total_scans = doctor.scans.count()

#     context = {
#         "doctor": doctor,
#         "pneumonia_count": pneumonia_count,
#         "normal_count": normal_count,
#         "total_scans": total_scans,
#     }

#     return render(request, "profile.html", context)


# def edit_profile(request):
#     doctor_id = request.session.get("doctor_id")

#     if not doctor_id:
#         return redirect("login")

#     try:
#         doctor = Doctor.objects.get(id=doctor_id)
#     except Doctor.DoesNotExist:
#         return redirect("login")

#     if request.method == "POST":

#         full_name = request.POST.get("full_name", "").strip()
#         email = request.POST.get("email", "").strip()
#         hospital_name = request.POST.get("hospital_name", "").strip()
#         role = request.POST.get("role", "").strip()

#         new_password = request.POST.get("new_password")
#         confirm_password = request.POST.get("confirm_password")

#         # Validation
#         if not full_name or not email or not hospital_name:
#             messages.error(request, "All fields are required.")
#             return redirect("edit_profile")

#         if Doctor.objects.filter(email=email).exclude(id=doctor.id).exists():
#             messages.error(request, "Email already in use.")
#             return redirect("edit_profile")

#         doctor.full_name = full_name
#         doctor.email = email
#         doctor.hospital_name = hospital_name
#         doctor.role = role

#         # Optional password update
#         if new_password:
#             if len(new_password) < 8:
#                 messages.error(request, "Password must be at least 8 characters.")
#                 return redirect("edit_profile")

#             if new_password != confirm_password:
#                 messages.error(request, "Passwords do not match.")
#                 return redirect("edit_profile")

#             doctor.set_password(new_password)

#         doctor.save()

#         messages.success(request, "Profile updated successfully.")
#         return redirect("profile")

#     return render(request, "edit_profile.html", {"doctor": doctor})


# def admin_login(request):
#     ADMIN_USERNAME = "admin"
#     ADMIN_PASSWORD = "admin"

#     if request.method == "POST":
#         username = request.POST.get("username")
#         password = request.POST.get("password")

#         if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
#             request.session['is_admin'] = True
#             return redirect('admin_dashboard')
#         else:
#             messages.error(request, "Invalid username or password.")
#             return redirect('admin_login')

#     return render(request, "admin_login.html")


# from .models import Doctor, XRayScan

# def admin_dashboard(request):

#     if not request.session.get('is_admin'):
#         return redirect('admin_login')

#     total_doctors = Doctor.objects.count()
#     total_scans = XRayScan.objects.count()
#     pneumonia_cases = XRayScan.objects.filter(prediction__iexact="Pneumonia").count()
#     normal_cases = XRayScan.objects.filter(prediction__iexact="Normal").count()

#     context = {
#         "total_doctors": total_doctors,
#         "total_scans": total_scans,
#         "pneumonia_cases": pneumonia_cases,
#         "normal_cases": normal_cases,
#     }

#     return render(request, "admin_dashboard.html", context)

# def admin_logout(request):
#     request.session.flush()
#     return redirect('home')


# from django.shortcuts import render, redirect, get_object_or_404
# from .models import Doctor


# # 🔹 List All Doctors
# from django.shortcuts import render
# from .models import Doctor
# from django.db.models import Q

# def admin_doctors(request):
#     if not request.session.get('is_admin'):
#         return redirect('admin_login')

#     doctors = Doctor.objects.all().order_by('-id')

#     name = request.GET.get('name')
#     created_date = request.GET.get('created_date')
#     medical_number = request.GET.get('medical_number')

#     # Name Filter
#     if name:
#         doctors = doctors.filter(
#             Q(full_name__icontains=name) |
#             Q(email__icontains=name)
#         )

#     # Medical ID Filter
#     if medical_number:
#         doctors = doctors.filter(medical_number__icontains=medical_number)

#     # Date Filter
#     if created_date:
#         doctors = doctors.filter(created_at__date=created_date)

#     context = {
#         'doctors': doctors
#     }

#     return render(request, 'admin_doctors.html', context)


# # 🔹 Delete Doctor
# def delete_doctor(request, doctor_id):

#     if not request.session.get('is_admin'):
#         return redirect('admin_login')

#     doctor = get_object_or_404(Doctor, id=doctor_id)
#     doctor.delete()

#     return redirect('admin_doctors')


# def admin_history(request):

#     scans = XRayScan.objects.all().order_by('-uploaded_at')

#     return render(request, "admin_history.html", {
#         'scans': scans
#     })






from django.shortcuts import render, redirect
from django.http import HttpResponseRedirect
from .models import Doctor
from django.utils import timezone
from django.contrib import messages


# def register_view(request):
#     if request.method == "POST":
#         full_name = request.POST.get("full_name", "").strip()
#         email = request.POST.get("email", "").strip()
#         hospital_name = request.POST.get("hospital_name", "").strip()
#         role = request.POST.get("role")
#         medical_number = request.POST.get("medical_number", "").strip()
#         password1 = request.POST.get("password1")
#         password2 = request.POST.get("password2")

#         # Empty field validation
#         if not all([full_name, email, hospital_name, role, medical_number, password1, password2]):
#             messages.error(request, "All fields are required.")
#             return redirect("register")

#         # Email unique
#         if Doctor.objects.filter(email=email).exists():
#             messages.error(request, "Email already registered.")
#             return redirect("register")

#         # Medical number unique
#         if Doctor.objects.filter(medical_number=medical_number).exists():
#             messages.error(request, "Medical ID already exists.")
#             return redirect("register")

#         # Password match
#         if password1 != password2:
#             messages.error(request, "Passwords do not match.")
#             return redirect("register")

#         # Password length
#         if len(password1) < 8:
#             messages.error(request, "Password must be at least 8 characters.")
#             return redirect("register")

#         # Create doctor
#         doctor = Doctor(
#             full_name=full_name,
#             email=email,
#             hospital_name=hospital_name,
#             role=role,
#             medical_number=medical_number
#         )
#         doctor.set_password(password1)
#         doctor.save()

#         messages.success(request, "Doctor registered successfully.")
#         return redirect("login")

#     return render(request, "register.html")


def register_view(request):
    hospitals = Hospital.objects.all()  # fetch all hospitals for the dropdown

    if request.method == "POST":
        full_name = request.POST.get("full_name", "").strip()
        email = request.POST.get("email", "").strip()
        hospital_id = request.POST.get("hospital")  # changed from hospital_name
        role = request.POST.get("role")
        medical_number = request.POST.get("medical_number", "").strip()
        password1 = request.POST.get("password1")
        password2 = request.POST.get("password2")

        # Empty field validation
        if not all([full_name, email, hospital_id, role, medical_number, password1, password2]):
            messages.error(request, "All fields are required.")
            return redirect("register")

        # Fetch hospital object
        try:
            hospital = Hospital.objects.get(id=hospital_id)
        except Hospital.DoesNotExist:
            messages.error(request, "Invalid hospital selected.")
            return redirect("register")

        # Email unique
        if Doctor.objects.filter(email=email).exists():
            messages.error(request, "Email already registered.")
            return redirect("register")

        # Medical number unique
        if Doctor.objects.filter(medical_number=medical_number).exists():
            messages.error(request, "Medical ID already exists.")
            return redirect("register")

        # Password match
        if password1 != password2:
            messages.error(request, "Passwords do not match.")
            return redirect("register")

        # Password length
        if len(password1) < 8:
            messages.error(request, "Password must be at least 8 characters.")
            return redirect("register")

        # Create doctor
        doctor = Doctor(
            full_name=full_name,
            email=email,
            hospital=hospital,  # link hospital object
            role=role,
            medical_number=medical_number
        )
        doctor.set_password(password1)
        doctor.save()

        messages.success(request, f"Doctor registered successfully under {hospital.hospital_name}.")
        return redirect("login")

    return render(request, "register.html", {"hospitals": hospitals})

def login_view(request):
    if request.method == "POST":
        medical_number = request.POST.get("medical_number")
        password = request.POST.get("password")

        try:
            doctor = Doctor.objects.get(medical_number=medical_number)

            if doctor.check_password(password):
                request.session["doctor_id"] = doctor.id
                request.session["doctor_name"] = doctor.full_name
                return redirect("userhome")
            else:
                messages.error(request, "Invalid password.")

        except Doctor.DoesNotExist:
            messages.error(request, "Doctor not found.")

    return render(request, "login.html")

from django.shortcuts import render, redirect
from .models import Doctor, XRayScan

# def userhome(request):
#     doctor_id = request.session.get("doctor_id")

#     if not doctor_id:
#         return redirect("login")

#     try:
#         doctor = Doctor.objects.get(id=doctor_id)
#     except Doctor.DoesNotExist:
#         return redirect("login")

#     # 📊 Dashboard Statistics
#     total_scans = XRayScan.objects.filter(doctor=doctor).count()
#     pneumonia_cases = XRayScan.objects.filter(doctor=doctor, prediction="Pneumonia").count()
#     normal_cases = XRayScan.objects.filter(doctor=doctor, prediction="Normal").count()

#     context = {
#         "doctor": doctor,
#         "total_scans": total_scans,
#         "pneumonia_cases": pneumonia_cases,
#         "normal_cases": normal_cases,
#     }

#     return render(request, "userhome.html", context)

# def userhome(request):
#     doctor_id = request.session.get("doctor_id")

#     if not doctor_id:
#         return redirect("login")

#     try:
#         doctor = Doctor.objects.get(id=doctor_id)
#     except Doctor.DoesNotExist:
#         return redirect("login")

#     total_scans = XRayScan.objects.filter(doctor=doctor).count()
#     pneumonia_cases = XRayScan.objects.filter(doctor=doctor, prediction="Pneumonia").count()
#     normal_cases = XRayScan.objects.filter(doctor=doctor, prediction="Normal").count()

#     # 👇 Recent Patient History
#     recent_scans = XRayScan.objects.filter(doctor=doctor).order_by('-uploaded_at')[:5]

#     context = {
#         "doctor": doctor,
#         "total_scans": total_scans,
#         "pneumonia_cases": pneumonia_cases,
#         "normal_cases": normal_cases,
#         "recent_scans": recent_scans
#     }

#     return render(request, "userhome.html", context)

# from django.db.models import Count, Q

# def userhome(request):
#     doctor_id = request.session.get("doctor_id")

#     if not doctor_id:
#         return redirect("login")

#     try:
#         doctor = Doctor.objects.get(id=doctor_id)
#     except Doctor.DoesNotExist:
#         return redirect("login")

#     # Doctor stats
#     total_scans = XRayScan.objects.filter(doctor=doctor).count()
#     pneumonia_cases = XRayScan.objects.filter(
#         doctor=doctor, prediction__iexact="Pneumonia"
#     ).count()
#     normal_cases = XRayScan.objects.filter(
#         doctor=doctor, prediction__iexact="Normal"
#     ).count()

#     recent_scans = XRayScan.objects.filter(
#         doctor=doctor
#     ).order_by('-uploaded_at')

#     # 👇 Hospital Stats
#     from django.db.models import Count, Q

#     filter_type = request.GET.get("type")        # pneumonia / normal
#     hospital_id = request.GET.get("hospital")    # hospital id

#     hospitals = Hospital.objects.annotate(
#         pneumonia_count=Count(
#             'images',
#             filter=Q(images__prediction__iexact="Pneumonia")
#         ),
#         normal_count=Count(
#             'images',
#             filter=Q(images__prediction__iexact="Normal")
#         ),
#         total_cases=Count('images')
#     )

#     selected_images = None

#     if hospital_id and filter_type:
#         selected_images = HospitalImage.objects.filter(
#             hospital_id=hospital_id,
#             prediction__iexact=filter_type
#         )

#     context = {
#         "doctor": doctor,
#         "total_scans": total_scans,
#         "pneumonia_cases": pneumonia_cases,
#         "normal_cases": normal_cases,
#         "recent_scans": recent_scans,
#         "hospitals": hospitals,
#         "selected_images": selected_images,
#     }

#     return render(request, "userhome.html", context)

from django.db.models import Count, Q
from django.shortcuts import render, redirect
from .models import Doctor, XRayScan, Hospital, HospitalImage

def userhome(request):
    doctor_id = request.session.get("doctor_id")
    if not doctor_id:
        return redirect("login")

    try:
        doctor = Doctor.objects.get(id=doctor_id)
    except Doctor.DoesNotExist:
        return redirect("login")

    # Doctor stats
    total_scans = XRayScan.objects.filter(doctor=doctor).count()
    bacterial_cases = XRayScan.objects.filter(doctor=doctor, prediction__iexact="Bacterial").count()
    viral_cases = XRayScan.objects.filter(doctor=doctor, prediction__iexact="Viral").count()
    normal_cases = XRayScan.objects.filter(doctor=doctor, prediction__iexact="Normal").count()

    recent_scans = XRayScan.objects.filter(doctor=doctor).order_by('-uploaded_at')

    # Hospital Stats
    filter_type = request.GET.get("type")        # bacterial / viral / normal
    hospital_id = request.GET.get("hospital")    # hospital id

    hospitals = Hospital.objects.annotate(
        bacterial_count=Count('doctors__scans', filter=Q(doctors__scans__prediction__iexact="Bacterial")),
        viral_count=Count('doctors__scans', filter=Q(doctors__scans__prediction__iexact="Viral")),
        normal_count=Count('doctors__scans', filter=Q(doctors__scans__prediction__iexact="Normal")),
        total_cases=Count('doctors__scans')
    )

    selected_images = None
    if hospital_id and filter_type:
        selected_images = XRayScan.objects.filter(
            doctor__hospital_id=hospital_id,
            prediction__iexact=filter_type
        )

    context = {
        "doctor": doctor,
        "total_scans": total_scans,
        "bacterial_cases": bacterial_cases,
        "viral_cases": viral_cases,
        "normal_cases": normal_cases,
        "recent_scans": recent_scans,
        "hospitals": hospitals,
        "selected_images": selected_images,
    }

    return render(request, "userhome.html", context)

def logout_view(request):
    logout(request)
    messages.success(request, 'You have been logged out successfully.')
    return redirect('home')

def profile(request):
    doctor_id = request.session.get("doctor_id")

    if not doctor_id:
        return redirect("login")

    doctor = Doctor.objects.get(id=doctor_id)

    pneumonia_count = doctor.scans.filter(
        prediction__icontains="PNEUMONIA"
    ).count()

    normal_count = doctor.scans.filter(
        prediction__icontains="NORMAL"
    ).count()

    total_scans = doctor.scans.count()

    context = {
        "doctor": doctor,
        "pneumonia_count": pneumonia_count,
        "normal_count": normal_count,
        "total_scans": total_scans,
    }

    return render(request, "profile.html", context)


def edit_profile(request):
    doctor_id = request.session.get("doctor_id")

    if not doctor_id:
        return redirect("login")

    try:
        doctor = Doctor.objects.get(id=doctor_id)
    except Doctor.DoesNotExist:
        return redirect("login")

    if request.method == "POST":

        full_name = request.POST.get("full_name", "").strip()
        email = request.POST.get("email", "").strip()
        hospital_name = request.POST.get("hospital_name", "").strip()
        role = request.POST.get("role", "").strip()

        new_password = request.POST.get("new_password")
        confirm_password = request.POST.get("confirm_password")

        # Validation
        if not full_name or not email or not hospital_name:
            messages.error(request, "All fields are required.")
            return redirect("edit_profile")

        if Doctor.objects.filter(email=email).exclude(id=doctor.id).exists():
            messages.error(request, "Email already in use.")
            return redirect("edit_profile")

        doctor.full_name = full_name
        doctor.email = email
        doctor.hospital_name = hospital_name
        doctor.role = role

        # Optional password update
        if new_password:
            if len(new_password) < 8:
                messages.error(request, "Password must be at least 8 characters.")
                return redirect("edit_profile")

            if new_password != confirm_password:
                messages.error(request, "Passwords do not match.")
                return redirect("edit_profile")

            doctor.set_password(new_password)

        doctor.save()

        messages.success(request, "Profile updated successfully.")
        return redirect("profile")

    return render(request, "edit_profile.html", {"doctor": doctor})


def admin_login(request):
    ADMIN_USERNAME = "admin"
    ADMIN_PASSWORD = "admin"

    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")

        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            request.session['is_admin'] = True
            return redirect('admin_dashboard')
        else:
            messages.error(request, "Invalid username or password.")
            return redirect('admin_login')

    return render(request, "admin_login.html")


# from .models import Doctor, XRayScan

# def admin_dashboard(request):

#     if not request.session.get('is_admin'):
#         return redirect('admin_login')

#     total_doctors = Doctor.objects.count()
#     total_scans = XRayScan.objects.count()
#     pneumonia_cases = XRayScan.objects.filter(prediction__iexact="Pneumonia").count()
#     normal_cases = XRayScan.objects.filter(prediction__iexact="Normal").count()

#     context = {
#         "total_doctors": total_doctors,
#         "total_scans": total_scans,
#         "pneumonia_cases": pneumonia_cases,
#         "normal_cases": normal_cases,
#     }

#     return render(request, "admin_dashboard.html", context)

from django.db.models import Count, Q
from django.shortcuts import render, redirect
from .models import Doctor, XRayScan, Hospital

def admin_dashboard(request):

    if not request.session.get('is_admin'):
        return redirect('admin_login')

    total_doctors = Doctor.objects.count()
    total_scans = XRayScan.objects.count()
    pneumonia_cases = XRayScan.objects.filter(prediction__iexact="Pneumonia").count()
    normal_cases = XRayScan.objects.filter(prediction__iexact="Normal").count()

    # GET filters
    hospital_id = request.GET.get("hospital")
    filter_type = request.GET.get("type")

    hospitals = Hospital.objects.annotate(
        bacterial_count=Count('doctors__scans', filter=Q(doctors__scans__prediction__iexact="Bacterial")),
        viral_count=Count('doctors__scans', filter=Q(doctors__scans__prediction__iexact="Viral")),
        normal_count=Count('doctors__scans', filter=Q(doctors__scans__prediction__iexact="Normal")),
        total_cases=Count('doctors__scans')
    )

    selected_images = None

    if hospital_id and filter_type:
        selected_images = XRayScan.objects.filter(
            doctor__hospital_id=hospital_id,
            prediction__iexact=filter_type
        ).order_by('-uploaded_at')

    context = {
        "total_doctors": total_doctors,
        "total_scans": total_scans,
        "pneumonia_cases": pneumonia_cases,
        "normal_cases": normal_cases,
        "hospitals": hospitals,
        "selected_images": selected_images
    }

    return render(request, "admin_dashboard.html", context)

def admin_logout(request):
    request.session.flush()
    return redirect('home')


from django.shortcuts import render, redirect, get_object_or_404
from .models import Doctor


# 🔹 List All Doctors
from django.shortcuts import render
from .models import Doctor
from django.db.models import Q

def admin_doctors(request):
    if not request.session.get('is_admin'):
        return redirect('admin_login')

    doctors = Doctor.objects.all().order_by('-id')

    name = request.GET.get('name')
    created_date = request.GET.get('created_date')
    medical_number = request.GET.get('medical_number')

    # Name Filter
    if name:
        doctors = doctors.filter(
            Q(full_name__icontains=name) |
            Q(email__icontains=name)
        )

    # Medical ID Filter
    if medical_number:
        doctors = doctors.filter(medical_number__icontains=medical_number)

    # Date Filter
    if created_date:
        doctors = doctors.filter(created_at__date=created_date)

    context = {
        'doctors': doctors
    }

    return render(request, 'admin_doctors.html', context)


# 🔹 Delete Doctor
def delete_doctor(request, doctor_id):

    if not request.session.get('is_admin'):
        return redirect('admin_login')

    doctor = get_object_or_404(Doctor, id=doctor_id)
    doctor.delete()

    return redirect('admin_doctors')


def admin_history(request):

    scans = XRayScan.objects.all().order_by('-uploaded_at')

    return render(request, "admin_history.html", {
        'scans': scans
    })


from .models import Hospital, HospitalImage
import re


def hospital_register(request):
    if request.method == "POST":
        hospital_name = request.POST.get("hospital_name", "").strip()
        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "").strip()
        phone = request.POST.get("phone", "").strip()
        address = request.POST.get("address", "").strip()

        errors = {}


        if not hospital_name:
            errors["hospital_name"] = "Hospital name is required."

        if not email:
            errors["email"] = "Email is required."
        elif not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            errors["email"] = "Enter a valid email address."
        elif Hospital.objects.filter(email=email).exists():
            errors["email"] = "Email already registered."

        if not password:
            errors["password"] = "Password is required."
        elif len(password) < 6:
            errors["password"] = "Password must be at least 6 characters."

        if not phone:
            errors["phone"] = "Phone number is required."
        elif not phone.isdigit() or len(phone) != 10:
            errors["phone"] = "Enter a valid 10-digit phone number."

        if not address:
            errors["address"] = "Address is required."

        if errors:
            return render(request, "hospital_register.html", {
                "errors": errors,
                "old": request.POST
            })

        Hospital.objects.create(
            hospital_name=hospital_name,
            email=email,
            password=password,
            phone=phone,
            address=address
        )

        return redirect("hospital_login")

    return render(request, "hospital_register.html")


def hospital_login(request):
    if request.method == "POST":
        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "").strip()

        errors = {}

        if not email:
            errors["email"] = "Email is required."

        if not password:
            errors["password"] = "Password is required."

        if errors:
            return render(request, "hospital_login.html", {
                "errors": errors,
                "old": request.POST
            })

        hospital = Hospital.objects.filter(email=email).first()

        if not hospital:
            errors["email"] = "No account found with this email."
            return render(request, "hospital_login.html", {
                "errors": errors
            })

        if hospital.password != password:
            errors["password"] = "Incorrect password."
            return render(request, "hospital_login.html", {
                "errors": errors
            })

        request.session["hospital_id"] = hospital.id
        return redirect("hospital_dashboard")

    return render(request, "hospital_login.html")

from django.shortcuts import render, redirect
from .models import Hospital, Doctor, XRayScan

def hospital_dashboard(request):
    hospital_id = request.session.get("hospital_id")
    if not hospital_id:
        return redirect("hospital_login")

    hospital = Hospital.objects.get(id=hospital_id)

    # Fetch all scans for doctors under this hospital
    all_scans = XRayScan.objects.filter(doctor__hospital=hospital)

    total_uploads = all_scans.count()
    total_normal = all_scans.filter(prediction="Normal").count()
    total_bacterial = all_scans.filter(prediction="Bacterial").count()
    total_viral = all_scans.filter(prediction="Viral").count()

    # Percentages
    normal_percent = (total_normal / total_uploads * 100) if total_uploads else 0
    bacterial_percent = (total_bacterial / total_uploads * 100) if total_uploads else 0
    viral_percent = (total_viral / total_uploads * 100) if total_uploads else 0

    context = {
        "hospital": hospital,
        "total_uploads": total_uploads,
        "total_normal": total_normal,
        "total_bacterial": total_bacterial,
        "total_viral": total_viral,
        "normal_percent": normal_percent,
        "bacterial_percent": bacterial_percent,
        "viral_percent": viral_percent,
    }

    return render(request, "hospital_dashboard.html", context)

def hospital_logout(request):
    request.session.flush()
    return redirect('home')

def hospital_profile(request):
    hospital_id = request.session.get("hospital_id")

    if not hospital_id:
        return redirect("hospital_login")

    hospital = Hospital.objects.get(id=hospital_id)

    return render(request, "hospital_profile.html", {
        "hospital": hospital
    })


def hospital_edit_profile(request):
    hospital_id = request.session.get("hospital_id")

    if not hospital_id:
        return redirect("hospital_login")

    hospital = Hospital.objects.get(id=hospital_id)

    if request.method == "POST":
        hospital_name = request.POST.get("hospital_name", "").strip()
        email = request.POST.get("email", "").strip()
        phone = request.POST.get("phone", "").strip()
        address = request.POST.get("address", "").strip()

        errors = {}


        if not hospital_name:
            errors["hospital_name"] = "Hospital name is required."

        if not email:
            errors["email"] = "Email is required."
        elif not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            errors["email"] = "Enter a valid email address."
        elif Hospital.objects.filter(email=email).exclude(id=hospital.id).exists():
            errors["email"] = "This email is already used by another hospital."

        if not phone:
            errors["phone"] = "Phone number is required."
        elif not phone.isdigit() or len(phone) != 10:
            errors["phone"] = "Enter a valid 10-digit phone number."

        if not address:
            errors["address"] = "Address is required."

        if errors:
            return render(request, "hospital_edit_profile.html", {
                "hospital": hospital,
                "errors": errors,
                "old": request.POST
            })

        hospital.hospital_name = hospital_name
        hospital.email = email
        hospital.phone = phone
        hospital.address = address
        hospital.save()

        return redirect("hospital_profile")

    return render(request, "hospital_edit_profile.html", {
        "hospital": hospital
    })


# def upload_hospital_image(request):
#     hospital_id = request.session.get("hospital_id")

#     if not hospital_id:
#         return redirect("hospital_login")

#     hospital = Hospital.objects.get(id=hospital_id)

#     if request.method == "POST":
#         image = request.FILES.get("image")

#         if not image:
#             return render(request, "upload_hospital_image.html", {
#                 "error": "Please select an image."
#             })

#         HospitalImage.objects.create(
#             hospital=hospital,
#             image=image
#         )

#         return redirect("view_hospital_images")

#     return render(request, "upload_hospital_image.html")

from django.shortcuts import render, redirect
from .models import Hospital, Doctor

def view_hospital_images(request):
    hospital_id = request.session.get("hospital_id")

    if not hospital_id:
        return redirect("hospital_login")

    # Get hospital
    hospital = Hospital.objects.get(id=hospital_id)

    # Get all doctors and their scans for this hospital
    doctors = hospital.doctors.prefetch_related('scans').all()

    return render(request, "view_hospital_images.html", {
        "hospital": hospital,
        "doctors": doctors
    })
from django.shortcuts import redirect, get_object_or_404
from django.contrib import messages
from .models import XRayScan

def delete_scan(request, scan_id):
    scan = get_object_or_404(XRayScan, id=scan_id)
    if request.method == "POST":
        scan.delete()
        messages.success(request, "Scan deleted successfully.")
    return redirect(request.META.get('HTTP_REFERER', 'hospital_dashboard'))

# from PIL import Image, ImageOps
# import numpy as np
# import tensorflow as tf

# def upload_hospital_image(request):
#     hospital_id = request.session.get("hospital_id")

#     if not hospital_id:
#         return redirect("hospital_login")

#     hospital = Hospital.objects.get(id=hospital_id)

#     prediction_result = None
#     confidence_score = None

#     if request.method == "POST":
#         image_file = request.FILES.get("image")

#         if not image_file:
#             return render(request, "upload_hospital_image.html", {
#                 "error": "Please select an image."
#             })

#         # Save image first
#         hospital_image = HospitalImage.objects.create(
#             hospital=hospital,
#             image=image_file
#         )

#         # -------- IMAGE PREPROCESS --------
#         image = Image.open(hospital_image.image.path).convert("RGB")
#         size = (224, 224)
#         image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

#         image_array = np.asarray(image)
#         normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1

#         data = np.expand_dims(normalized_image_array, axis=0)

#         # -------- PREDICT --------
#         prediction = model.predict(data)

#         normal_prob = float(prediction[0][0]) * 100
#         pneumonia_prob = float(prediction[0][1]) * 100

#         index = np.argmax(prediction)

#         prediction_result = "Normal" if index == 0 else "Pneumonia"
#         confidence_score = float(prediction[0][index]) * 100

#         # -------- SAVE RESULT --------
#         hospital_image.prediction = prediction_result
#         hospital_image.confidence = confidence_score
#         hospital_image.save()

#         return render(request, "upload_hospital_image.html", {
#             "success": "Image uploaded and analyzed successfully!",
#             "prediction": prediction_result,
#             "confidence": confidence_score,
#             "normal_prob": normal_prob,
#             "pneumonia_prob": pneumonia_prob,
#             "uploaded_image": hospital_image.image.url
#         })

#     return render(request, "upload_hospital_image.html")


# import tensorflow as tf
# import cv2
# import numpy as np
# import base64
# import io
# import os

# from PIL import Image, ImageOps
# from django.shortcuts import render, redirect
# from django.conf import settings

# from .models import Hospital, HospitalImage
# from tensorflow.keras.models import load_model


# # Load model once (IMPORTANT)
# MODEL_PATH = os.path.join(settings.BASE_DIR, "final.h5")
# model = load_model(MODEL_PATH, compile=False)


# def upload_hospital_image(request):

#     hospital_id = request.session.get("hospital_id")

#     if not hospital_id:
#         return redirect("hospital_login")

#     hospital = Hospital.objects.get(id=hospital_id)

#     result = None
#     heatmap_image = None
#     uploaded_image = None

#     normal_prob = None
#     bacterial_prob = None
#     viral_prob = None

#     if request.method == "POST" and request.FILES.get("image"):

#         image_file = request.FILES["image"]

#         # Save image
#         hospital_image = HospitalImage.objects.create(
#             hospital=hospital,
#             image=image_file
#         )

#         # -------- IMAGE PREPROCESS --------

#         image = Image.open(image_file).convert("RGB")
#         size = (224, 224)

#         image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)

#         image_array = np.asarray(image)

#         normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
#         data = np.expand_dims(normalized_image_array, axis=0)

#         # -------- PREDICT --------

#         prediction = model.predict(data)

#         index = np.argmax(prediction)

#         if index == 0:
#             result = "Normal"
#         elif index == 1:
#             result = "Bacterial Pneumonia"
#         else:
#             result = "Viral Pneumonia"

#         normal_prob = float(prediction[0][0]) * 100
#         bacterial_prob = float(prediction[0][1]) * 100
#         viral_prob = float(prediction[0][2]) * 100

#         # -------- GRADCAM --------

#         heatmap = generate_gradcam(model, data)

#         heatmap = heatmap / np.max(heatmap)
#         heatmap = np.uint8(255 * heatmap)

#         heatmap = cv2.resize(heatmap, (224, 224))
#         heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

#         original_img = cv2.resize(image_array, (224, 224))
#         original_img = original_img.astype(np.uint8)

#         superimposed = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)

#         # Convert heatmap to base64
#         heatmap_pil = Image.fromarray(superimposed)

#         buffer = io.BytesIO()
#         heatmap_pil.save(buffer, format="PNG")

#         heatmap_image = base64.b64encode(buffer.getvalue()).decode()

#         # Convert uploaded image to base64
#         buffer2 = io.BytesIO()
#         image.save(buffer2, format="PNG")

#         uploaded_image = base64.b64encode(buffer2.getvalue()).decode()

#         # Save prediction
#         hospital_image.prediction = result
#         hospital_image.heatmap = heatmap_image
#         hospital_image.save()

#     return render(request, "upload_hospital_image.html", {
#         "prediction": result,
#         "uploaded_image": uploaded_image,
#         "heatmap_image": heatmap_image,
#         "normal_prob": round(normal_prob, 2) if normal_prob else None,
#         "bacterial_prob": round(bacterial_prob, 2) if bacterial_prob else None,
#         "viral_prob": round(viral_prob, 2) if viral_prob else None
#     })
    

def admin_hospital_history(request):

    scans = HospitalImage.objects.all().order_by('-uploaded_at')

    return render(request, "admin_hospital_history.html", {
        'scans': scans
    })

from .models import Doctor, Hospital
from django.shortcuts import render, redirect


def hospital_doctors(request):

    if 'hospital_id' not in request.session:
        return redirect('hospital_login')

    hospital = Hospital.objects.get(id=request.session['hospital_id'])

    doctors = Doctor.objects.filter(hospital=hospital)

    return render(request, 'hospital_doctors.html', {
        'doctors': doctors,
        'hospital': hospital
    })