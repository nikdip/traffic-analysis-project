#  Traffic Analysis System (Vehicle Detection + Speed Estimation)

##  Overview
This project is a computer vision-based Traffic Analysis System built using Python and OpenCV. It detects vehicles in a video, tracks them, counts them, and estimates their speed between two reference lines.

---

##  Features
- Vehicle detection using background subtraction
- Vehicle tracking with ID assignment
- Vehicle counting using virtual line crossing
- Speed estimation in km/h
- Real-time video processing

---

##  Tech Stack
- Python
- OpenCV
- NumPy

---

##  Project Structure

traffic-analysis-project/
│
├── main.py
├── traffic.mp4
├── requirements.txt
├── README.md



---

##  Installation

### 1. Clone repository
```bash
git clone https://github.com/nikdip/traffic-analysis-project.git
cd traffic-analysis-project

pip install -r requirements.txt