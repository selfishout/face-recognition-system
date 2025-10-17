"""
Face Recognition System Implementation
"""

import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import numpy as np
import cv2


class FaceRecognitionSystem:
    """Complete face recognition system."""
    
    def __init__(self, device=None):
        """Initialize face recognition system."""
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Face detector
        self.mtcnn = MTCNN(keep_all=True, device=self.device)
        
        # Face embedding model
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        
        # Database of known faces
        self.known_faces = {}
        
        print(f"Face Recognition System initialized on {self.device}")
    
    def detect_faces(self, image_path):
        """Detect faces in an image."""
        image = Image.open(image_path)
        
        # Detect faces
        boxes, probs = self.mtcnn.detect(image)
        
        if boxes is None:
            return []
        
        faces = []
        for box, prob in zip(boxes, probs):
            faces.append({
                'bbox': box.tolist(),
                'confidence': float(prob)
            })
        
        return faces
    
    def get_embedding(self, image_path):
        """Extract face embedding."""
        image = Image.open(image_path)
        
        # Detect and align face
        face = self.mtcnn(image)
        
        if face is None:
            return None
        
        # Get embedding
        with torch.no_grad():
            face = face.unsqueeze(0).to(self.device)
            embedding = self.resnet(face)
        
        return embedding.cpu().numpy()
    
    def register_face(self, image_path, name):
        """Register a face in the database."""
        embedding = self.get_embedding(image_path)
        
        if embedding is None:
            print(f"No face detected in {image_path}")
            return False
        
        self.known_faces[name] = embedding
        print(f"Registered {name}")
        return True
    
    def recognize_face(self, image_path, threshold=0.6):
        """Recognize a face."""
        embedding = self.get_embedding(image_path)
        
        if embedding is None:
            return {'name': 'Unknown', 'confidence': 0.0}
        
        # Compare with known faces
        min_distance = float('inf')
        best_match = 'Unknown'
        
        for name, known_embedding in self.known_faces.items():
            distance = np.linalg.norm(embedding - known_embedding)
            if distance < min_distance:
                min_distance = distance
                best_match = name
        
        # Check threshold
        if min_distance > threshold:
            best_match = 'Unknown'
        
        return {
            'name': best_match,
            'confidence': max(0, 1 - min_distance),
            'distance': float(min_distance)
        }
    
    def verify_faces(self, image1_path, image2_path, threshold=0.6):
        """Verify if two faces match."""
        emb1 = self.get_embedding(image1_path)
        emb2 = self.get_embedding(image2_path)
        
        if emb1 is None or emb2 is None:
            return {'is_match': False, 'confidence': 0.0}
        
        distance = np.linalg.norm(emb1 - emb2)
        is_match = distance < threshold
        confidence = max(0, 1 - distance)
        
        return {
            'is_match': is_match,
            'confidence': float(confidence),
            'distance': float(distance)
        }


if __name__ == "__main__":
    print("Face Recognition System Module")
    print("Usage: fr = FaceRecognitionSystem()")
    print("       fr.register_face('john.jpg', 'John Doe')")
    print("       result = fr.recognize_face('unknown.jpg')")

