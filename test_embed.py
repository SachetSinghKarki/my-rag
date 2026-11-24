from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "The waiting period for pre-existing conditions is 12 months.",
    "You must wait one year before claims related to prior illnesses are covered",
    "Water damage from burst pipes is covered up to $50,000"
    
]

embeddings = model.encode(sentences)
print("Shape", embeddings.shape)
print("First vector (first 10 numbers): ", embeddings[0][:10])