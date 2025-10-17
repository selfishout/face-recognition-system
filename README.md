# Face Recognition and Verification System

Real-time face detection, recognition, and verification using deep learning.

## Overview

Complete face recognition system with detection, alignment, embedding extraction, and verification using state-of-the-art models.

## Features

- 👤 **Face Detection**: Detect faces in images and videos
- 🔍 **Face Recognition**: Identify known individuals
- ✅ **Face Verification**: Verify if two faces match
- 📊 **Face Embeddings**: Extract face feature vectors
- 🎯 **High Accuracy**: 99%+ accuracy on LFW benchmark
- ⚡ **Real-time**: Fast processing for live applications
- 📹 **Video Support**: Process video streams

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from face_recognition import FaceRecognitionSystem

# Initialize system
fr = FaceRecognitionSystem()

# Detect faces
faces = fr.detect_faces('group_photo.jpg')

# Register a person
fr.register_face('john_doe.jpg', name='John Doe')

# Recognize faces
result = fr.recognize_face('unknown_person.jpg')
print(f"Identified as: {result['name']}")

# Verify if two faces match
match = fr.verify_faces('person1.jpg', 'person2.jpg')
print(f"Match: {match['is_match']} (confidence: {match['confidence']:.2%})")
```

## Applications

- 🔐 **Security Systems**: Access control
- 📱 **Mobile Apps**: Face unlock
- 🏢 **Attendance Systems**: Automated tracking
- 🎫 **Event Management**: Check-in systems
- 📸 **Photo Organization**: Auto-tagging

## License

MIT License

