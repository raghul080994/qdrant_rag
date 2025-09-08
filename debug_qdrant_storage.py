from qdrant_client import QdrantClient

# Connect to Qdrant (adjust host/port if needed)
client = QdrantClient(host="localhost", port=6333)

# Name of your collection
collection_name = "sebi_circulars"

# 1. Get collection info
info = client.get_collection(collection_name)
print("Raw collection info object:")
print(info)

# Extract points count & vector dimension
points_count = getattr(info, "points_count", None)
dim = getattr(info.config.params.vectors, "size", None)

print(f"\nPoints count: {points_count}")
print(f"Vector dimension: {dim}")

# 2. Estimate raw vector storage
if points_count and dim:
    approx_bytes = points_count * dim * 4   # float32 = 4 bytes
    approx_mb = approx_bytes / (1024 * 1024)
    print(f"Approximate vector storage: {approx_mb:.2f} MB")
else:
    print("Could not extract dimension or points_count properly")
