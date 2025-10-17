"""Demo for Face Recognition System"""

from face_recognition import FaceRecognitionSystem

def main():
    print("=" * 70)
    print("Face Recognition System Demo")
    print("=" * 70)
    
    print("\nInitializing face recognition system...")
    fr = FaceRecognitionSystem()
    
    print("\n✓ Ready for face recognition!")
    print("\nFeatures:")
    print("  • Face Detection: Detect faces in images")
    print("  • Face Recognition: Identify known individuals")
    print("  • Face Verification: Verify if two faces match")
    print("  • Face Embeddings: Extract 512-dim feature vectors")
    
    print("\nExample usage:")
    print("  # Register known faces")
    print("  fr.register_face('john_doe.jpg', 'John Doe')")
    print("  fr.register_face('jane_smith.jpg', 'Jane Smith')")
    print()
    print("  # Recognize unknown face")
    print("  result = fr.recognize_face('unknown.jpg')")
    print("  print(f\"Identified as: {result['name']}\")")
    print()
    print("  # Verify two faces")
    print("  match = fr.verify_faces('face1.jpg', 'face2.jpg')")
    print("  print(f\"Match: {match['is_match']}\")")

if __name__ == "__main__":
    main()

