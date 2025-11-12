
````markdown
# 🌸 Iris Classification API — MLOps with MLflow, FastAPI & Docker

A production-ready **Iris Flower Classifier API** built using **FastAPI**, **MLflow**, and **Docker**.  
This project demonstrates the **end-to-end MLOps pipeline** — from model training and experiment tracking to model serving and containerized deployment.

---

## 🧠 Project Overview

This project automates the **training, versioning, and serving** of a Machine Learning model to classify Iris flowers based on their sepal and petal measurements.  
It follows an MLOps workflow where models are tracked using **MLflow**, and the best model is deployed through a **FastAPI** service inside a **Docker container**.

---

## 🏗️ Architecture

```mermaid
graph LR
A[Train Model with MLflow] --> B[Save Artifacts to ./mlruns]
B --> C[FastAPI Loads Model using mlflow.sklearn.load_model()]
C --> D[Containerized using Docker]
D --> E[Serve Prediction API at /predict]
````

---

## ⚙️ Tech Stack

* **Python 3.11**
* **FastAPI** — REST API framework
* **MLflow** — Model tracking & versioning
* **NumPy** — Data preprocessing
* **Docker** — Containerization and deployment
* **Uvicorn** — ASGI server for FastAPI

---

## 📂 Project Structure

```
mlops1/
│
├── app/
│   ├── main.py              # FastAPI application
│   ├── model_loader.py      # Model loading logic (from MLflow or pickle)
│   └── __init__.py
│
├── mlruns/                  # MLflow tracking folder (auto-created)
│   └── 0/<run_id>/artifacts/model/
│       └── model.pkl
│
├── Dockerfile               # Docker build configuration
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🚀 Running the Project Locally (Without Docker)

### 1️⃣ Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate    # For Linux/Mac
venv\Scripts\activate       # For Windows
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run FastAPI app

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4️⃣ Test the API

Open your browser at 👉 **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)**

---

## 🐳 Running with Docker

### 1️⃣ Build Docker image

```bash
docker build -t mlops_iris .
```

### 2️⃣ Run container with MLflow model mounted

> ⚠️ Ensure your trained model exists at
> `C:\Users\hp\Documents\mlops1\mlruns\0\<run_id>\artifacts\model\model.pkl`

```bash
docker run -p 8000:8000 ^
  -v "C:\Users\hp\Documents\mlops1\mlruns":/app/mlruns ^
  mlops_iris
```

(For Linux/Mac:)

```bash
docker run -p 8000:8000 \
  -v "$(pwd)/mlruns:/app/mlruns" \
  mlops_iris
```

---

## 🔍 API Endpoint

### **POST /predict**

**Request Body:**

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

**Response:**

```json
{
  "predicted class": 0
}
```

---

## 🧩 Example Code Snippet

```python
import requests

data = {
    "sepal_length": 6.2,
    "sepal_width": 3.4,
    "petal_length": 5.4,
    "petal_width": 2.3
}

response = requests.post("http://127.0.0.1:8000/predict", json=data)
print(response.json())
```

---

## 🧱 Dockerfile Overview

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

---

## 🧰 Troubleshooting

| Issue                                                    | Possible Cause                    | Fix                                                          |
| -------------------------------------------------------- | --------------------------------- | ------------------------------------------------------------ |
| `No such file or directory: '/app/mlruns/.../model.pkl'` | MLflow model not mounted          | Use `-v` flag correctly in `docker run`                      |
| `Failed to download artifacts`                           | Wrong run ID or missing artifacts | Verify correct run ID in `mlruns/0/<run_id>/artifacts/model` |
| API not accessible                                       | Container not running properly    | Check logs using `docker logs <container_id>`                |

---

## 🧩 Future Improvements

* ✅ Use a **SQLite backend** for MLflow tracking instead of filesystem
* ✅ Integrate **CI/CD pipeline** (GitHub Actions)
* ✅ Deploy on **AWS EC2 / GCP Cloud Run**
* ✅ Add **Prometheus + Grafana** monitoring

---

## 👨‍💻 Author

**Roshan Salunke**
*Data Science & MLOps Engineer*


---

