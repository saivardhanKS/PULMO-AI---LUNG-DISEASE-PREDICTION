# PULMOAI: DenseNet121 Chest X-Ray Medical Classifier

A full-stack, AI-powered medical web application designed to analyze chest X-rays. It automatically detects respiratory conditions (Normal, Pneumonia, Tuberculosis, and Foreign Objects) using a custom-trained DenseNet121 deep-learning model, and inherently generates Grad-CAM heatmaps to provide visual proof of its predictions.

---

## 🔬 Model Performance Metrics

The AI was successfully trained over 20 epochs using PyTorch `ImageFolder` with a rigorous Best-Model Checkpointer (which caches weights at peak validation performance) alongside heavy Dropout (`p=0.5`) and L2 Regularization data augmentation to fiercely avoid over-fitting.

**Final Evaluation Metrics (Epoch 5 Peak Weights):**
- **Overall Accuracy:** 87%
- **Pneumonia Detection:** 98% Precision | 94% Recall
- **Tuberculosis Detection:** 100% Precision | 51% Recall

All finalized deep-learning weights are safely captured and stored in `backend/pulmoai_densenet121.pth`.

---

## 🚀 How to Run the Application

If you restart your computer or close out your editor, you need to spin up the AI Server and the Web Interface to use the tool.

Open **two separate PowerShell terminals** and run these commands exactly:

### Terminal 1: Start the AI Backend
This exposes the PyTorch DenseNet inference engine and the Grad-CAM generator to your local network.

1. Navigate to your backend folder:
   ```powershell
   cd d:\PULMOAI-2\PULMOAI-2\backend
   ```
2. Start the FastAPI server using your local Python 3.11 environment:
   ```powershell
   & "C:\Users\K Sai Mahi vardhan\AppData\Local\Programs\Python\Python311\python.exe" main.py
   ```
*(Keep this terminal open in the background!)*

### Terminal 2: Start the React Web Interface
This spins up the premium Vite/Tailwind web dashboard.

1. Navigate to your frontend folder:
   ```powershell
   cd d:\PULMOAI-2\PULMOAI-2\frontend
   ```
2. Start the Vite server:
   ```powershell
   npm run dev
   ```
3. Open your favorite web browser (Chrome, Edge, etc.) and go to: **[http://localhost:5173/](http://localhost:5173/)**

---

## 🧠 Model Retraining

If you acquire a more comprehensive dataset in the future, you can simply replace the images in the `D:\pulmoAI dataset` folder. 

First, execute the restructuring script which separates your single data folder into an 80/20 train and validation split natively readable by PyTorch `ImageFolder`:
```powershell
& "C:\Users\K Sai Mahi vardhan\AppData\Local\Programs\Python\Python311\python.exe" split_dataset.py
```

Then, trigger the Deep-Learning loop to update your `.pth` weights file:
```powershell
& "C:\Users\K Sai Mahi vardhan\AppData\Local\Programs\Python\Python311\python.exe" train.py
```
