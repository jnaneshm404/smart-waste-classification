# Smart Waste Classification System

A Streamlit web application that detects waste items in images and recognizes the environment to provide context-aware disposal recommendations.

**Live demo:** *[smart-waste-classification](https://smart-waste-classification-ai.streamlit.app/)*

## Features

- **Waste detection** using YOLOv8 (plastic, paper, glass, metal, cardboard, organic)
- **Environment recognition** using Places365 ResNet50 with top-5 keyword mapping (beach, street, park, home, market, industrial area)
- **Context-aware recommendations** based on detected waste and environment
- Upload images or use webcam
- Adjustable detection confidence threshold
- Deployed on Streamlit Community Cloud

## Project Structure

```
smart-waste-classification/
├── app/
│   ├── app.py
│   ├── model_utils.py
│   ├── recommendations.py
│   └── weights/
│       ├── waste_yolov8.pt
│       ├── resnet50_places365.pth.tar
│       └── categories_places365.txt
├── colab/
│   ├── 01_train_yolov8_waste_detection.py
│   └── 02_train_environment_classifier.py
├── requirements.txt
├── packages.txt
├── runtime.txt
├── .gitignore
└── README.md
```

## How It Works

1. User uploads an image or takes a photo.
2. YOLOv8 detects waste objects and draws bounding boxes.
3. Places365 classifies the scene and maps it to one of the target environments.
4. The system combines both results and displays disposal recommendations.

## Running Locally

```bash
pip install -r requirements.txt
cd app
streamlit run app.py
```

## Deployment

The app is deployed on Streamlit Community Cloud.

- Main file path: `app/app.py`
- Required root files: `requirements.txt`, `packages.txt`, `runtime.txt`

## Technologies

- YOLOv8 (Ultralytics)
- Places365 (ResNet50)
- Streamlit
- PyTorch
- OpenCV

## Limitations

- Detection accuracy depends on the training dataset and can miss objects in cluttered scenes.
- Environment recognition uses pretrained Places365 with keyword mapping and may not be perfect for all scenes.
- Performance can be improved with additional training data and longer training.

## Team

- Jnanesh M
- Harshith Kumar

## License

This project was developed as part of an academic assignment.
