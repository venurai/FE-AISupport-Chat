from embedding_service import generate_embedding

sample_text = """
Engineers can browse available jobs and apply
for suitable opportunities on the marketplace.
"""

embedding = generate_embedding(sample_text)

print("Embedding generated successfully!")
print("Vector dimensions:", len(embedding))
print("First 5 values:", embedding[:5])