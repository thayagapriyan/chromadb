import chromadb
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import numpy as np

def visualize():
    # 1. Connect to your local database folder
    client = chromadb.PersistentClient(path="./chroma_storage")
    
    try:
        collection = client.get_collection(name="engineering_knowledge_base")
    except Exception:
        print("Collection not found. Please run your ingestion script first!")
        return

    # 2. Retrieve data including the high-dimensional embeddings
    data = collection.get(include=['embeddings', 'documents', 'metadatas'])

    # Use len() to avoid the 'ambiguous' ValueError with NumPy arrays
    if len(data['ids']) == 0:
        print("The collection is empty. Add some documents first!")
        return

    # Convert to NumPy array for mathematical processing
    embeddings = np.array(data['embeddings'])
    documents = data['documents']
    # Extract categories from metadata for coloring the dots
    categories = [m['category'] for m in data['metadatas']]

    print(f"Processing {len(documents)} vectors...")

    # 3. Dimensionality Reduction
    # We reduce the 384-dimension vectors down to 2 dimensions for the screen
    pca = PCA(n_components=2)
    reduced_vectors = pca.fit_transform(embeddings)

    # 4. Plotting the results
    plt.figure(figsize=(12, 8))
    
    # Define a distinct color for each category
    colors_map = {
        'cloud': '#3498db',        # Blue
        'programming': '#2ecc71',  # Green
        'databases': '#e74c3c'     # Red
    }

    seen_labels = set()

    for i in range(len(reduced_vectors)):
        cat = categories[i]
        label = cat if cat not in seen_labels else ""
        seen_labels.add(cat)
        
        # Plot the point
        plt.scatter(
            reduced_vectors[i, 0], 
            reduced_vectors[i, 1], 
            c=colors_map.get(cat, 'gray'),
            s=150,
            edgecolors='black',
            alpha=0.8,
            label=label
        )
        
        # Add a text label next to each point (showing first 20 chars of doc)
        short_text = (documents[i][:20] + '..') if len(documents[i]) > 20 else documents[i]
        plt.annotate(
            short_text, 
            (reduced_vectors[i, 0], reduced_vectors[i, 1]),
            textcoords="offset points", 
            xytext=(5,5), 
            fontsize=9
        )

    plt.title("Vector Space Visualization: How ChromaDB 'Sees' Your Data", fontsize=14)
    plt.xlabel("Principal Component 1 (Semantic Variance)")
    plt.ylabel("Principal Component 2 (Semantic Variance)")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    
    print("Opening Chart... Close the window to continue learning.")
    plt.show()

if __name__ == "__main__":
    visualize()